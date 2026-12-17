"""COCFARM (farmbot) control window, built with PySide6 (Qt 6) and Fluent Widgets.

* Pages are grouped by what the player wants to do (Dashboard, each village,
  Wars & raids, When to play, Like a person, History, Advanced), most in tabs; a new install gets the onboarding (farmbot/tour.py).
* The Dashboard and the title bar always show what the bot is doing in plain words
  (farmbot/friendly.py), and problems come with a button for the fix.
* Every setting is a Fluent setting card with its explanation underneath,
  and that line turns into the error message if the value is invalid.
* Settings save automatically as soon as they are valid, and a running
  bot picks them up at its next step. Light and dark themes.

Keys: F5 start/resume · Esc pause, then Esc again to stop now · Ctrl+1…8 switch page ·
Tab between controls, Enter presses the focused button.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import html
import io
import json
import logging
import queue
import sys
import threading
import time
from datetime import datetime
from functools import partial
from html import escape
from pathlib import Path
from typing import Any
from collections.abc import Callable, Iterable

import numpy as np
from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QEvent, QFileInfo, QObject, QPoint, QPointF, QPropertyAnimation, QRect,
                            QRectF, QSize, Qt, QTimer, QVariantAnimation)
from PySide6.QtGui import (QBrush, QColor, QCursor, QFont, QFontMetrics, QIcon, QImage, QKeySequence,
                           QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient, QShortcut)
from PySide6.QtWidgets import (QAbstractButton, QApplication, QFileDialog, QFileIconProvider, QGraphicsOpacityEffect, QGridLayout, QHBoxLayout, QHeaderView, QLabel,
                               QFrame, QListWidgetItem, QPlainTextEdit, QPushButton, QSizePolicy, QStackedWidget, QVBoxLayout, QWidget)

# Loading QFluentWidgets prints an ad for its Pro version, which the windowed
# exe would write to farmbot.log: load it with printing switched off.
with contextlib.redirect_stdout(io.StringIO()):
    import qfluentwidgets  # noqa: F401
from qfluentwidgets import (BodyLabel, CaptionLabel, CheckBox, ComboBox, EditableComboBox, ElevatedCardWidget, ExpandSettingCard,
                            Action, FluentIcon as FIF, FluentWindow, InfoBadge, InfoBadgePosition, InfoBar, InfoBarIcon, InfoBarPosition, LineEdit, ListWidget, MessageBox, MessageBoxBase,
                            NavigationAvatarWidget, NavigationDisplayMode, NavigationItemPosition, PlainTextEdit, PrimaryDropDownPushButton, PrimaryPushButton, ProgressBar, PushButton,
                            FlowLayout, IconWidget, MenuAnimationType, RoundMenu, SegmentedWidget,
                            SettingCard, SettingCardGroup, SimpleCardWidget, Slider, SmoothScrollArea,
                            StrongBodyLabel, SubtitleLabel, SwitchButton, Theme, TitleLabel, TogglePushButton,
                            TransparentPushButton, TransparentToolButton,
                            isDarkTheme, qconfig, setCustomStyleSheet, setTheme, setThemeColor)

from farmbot import (__version__, accounts, catalog, diag, gamedata, icons, instances, onboarding, open_now, snapshots, splash, standard, townhall,
                     upgradable, wakeup)
from farmbot.config import EMULATORS, Config, DeviceConfig, ProfilesConfig, ensure_config, load_config, save_config, unreachable_minimums, unreachable_note
from farmbot.form import BY_PATH, apply_form, form_values, parse_amount, plan_summary, validate
from farmbot import gui_lang, i18n
from farmbot.i18n import tr
from farmbot.friendly import Problem, Status, describe_status, explain, in_sentence
from farmbot.geometry import Rect
from farmbot.glyphs import Glyph
from farmbot.human import HABITS
from farmbot.timings import Timings, cost, duration
from farmbot.vision import TemplateLibrary

log = logging.getLogger(__name__)

APP_NAME = "COCFARM"
ASSETS = Path(__file__).parent / "assets"
LOGO = ASSETS / "cocfarm.png"
ICON_TOOLS = getattr(FIF, "DEVELOPER_TOOLS", FIF.SETTING)
ICON_SCREEN = getattr(FIF, "FIT_PAGE", FIF.ZOOM)
UPGRADE_HELP = ("Spends full storages on the dearest upgrades while builders are free. Off by default: "
                "it spends loot.")
ORDER_HELP = ("Top first: each takes what it can before the next. The arrows move one; the switch turns it off.")
FIRST_HELP = ("Then the rest. Army: camps, barracks, the laboratory and the like. Any: the dearest of any kind. "
              "Off while buildings are picked below.")
ONLY_HELP = ("Pick buildings and put them in order: the first gets a builder first. None picked: any building.")
EQUIPMENT_HELP = ("Pick equipment and put it in order: the Blacksmith upgrades the first your ore covers. "
                  "None picked: any.")
RESEARCH_HELP = ("Pick units and put them in order: the laboratory researches the first it can pay for. "
                 "None picked: any.")


class Tone:
    """A colour with a twin for the light theme; formats as whichever theme
    is showing. Every pair keeps text at WCAG AA contrast (4.5:1) on its
    theme's cards."""

    def __init__(self, dark: str, light: str):
        self.dark, self.light = dark, light

    def __str__(self) -> str:
        return self.dark if isDarkTheme() else self.light

    def __format__(self, spec: str) -> str:
        return format(str(self), spec)


# Buttons and the like: white text on the light theme's accent reads 5.5:1
# (the dark theme's would be 2.9:1); the dark theme's buttons carry dark text.
ACCENT = Tone("#38bdf8", "#0369a1")
ON_ACCENT = Tone("#071524", "#ffffff")  # text on an ACCENT background
GOOD = Tone("#34d399", "#0f7b0f")
PET = Tone("#2dd4bf", "#0b7a68")  # the Pet House's column on the Builders card
BAD = Tone("#fb7185", "#c42b1c")
WARN = Tone("#fbbf24", "#8a5a00")
MUTED = Tone("#94a3b8", "#475569")
TEXT = Tone("#e2e8f0", "#0f172a")
SUBTLE = Tone("rgba(56,189,248,0.09)", "rgba(2,132,199,0.08)")  # frosted chip/tile fill
LINE = Tone("rgba(148,203,248,0.16)", "rgba(15,23,42,0.11)")  # frosted glass borders & dividers
TILE_BG = Tone("rgba(13,23,40,0.58)", "rgba(255,255,255,0.78)")  # inner glass tile surface
LOG_BG = Tone("rgba(7,13,24,0.72)", "rgba(241,245,249,0.88)")  # translucent activity log surface
CARD_RADIUS = 18
RESOURCE_COLOURS = {"gold": Tone("#fbbf24", "#b45309"), "elixir": Tone("#c084fc", "#7e22ce"),
                    "dark": Tone("#38bdf8", "#0369a1")}
RESOURCES = (("gold", "Gold"), ("elixir", "Elixir"), ("dark", "Dark elixir"))
STATES = {  # chip text colour, chip background: the same in both themes
    "ready": ("#e2e8f0", "#1e293b"),
    "running": ("#ffffff", "#0369a1"),
    "attacking": ("#ffffff", "#9a3412"),
    "paused": ("#1b1b1b", "#fbbf24"),
    "waiting": ("#ffffff", "#0369a1"),
    "stopped": ("#e2e8f0", "#334155"),
    "problem": ("#ffffff", "#be123c"),
}
THEMES = {"auto": "Follow Windows", "light": "Light", "dark": "Dark"}

_TINTED: list[tuple[QWidget, Any, str]] = []  # every coloured widget, to recolour on a theme change


NOTICE_LONG = 60  # characters of title and text past which a bar puts the text under the title
ACCOUNT_POLL = 0.5  # seconds between looks, from the bot's thread, at whether the window has picked the profile
HAND_OFF_POLL = 1.0  # seconds between looks at Stop while the emulator is closed for another farm's turn


def notice(icon: InfoBarIcon, title: str, content: str, duration: int, parent: QWidget,
           button: QWidget | None = None) -> InfoBar:
    """A bar in the window's bottom right corner. A longer one, or one with
    a button, puts its text under the title and the button under that, so
    it stays inside the window; it's shown once the button is in, being
    placed by its full width."""
    orient = Qt.Vertical if button is not None or len(title) + len(content) > NOTICE_LONG else Qt.Horizontal
    bar = InfoBar(icon, title, content, orient, duration=duration, position=InfoBarPosition.BOTTOM_RIGHT,
                  parent=parent)
    if button is not None:
        bar.addWidget(button)
    bar.show()
    return bar


def timings_phases(village: str) -> list[str]:
    from farmbot.timings import PHASES
    return list(PHASES[village])


def tint(widget: QWidget, tone: Any, extra: str = "") -> QWidget:
    """Colour ``widget``'s text (``None``: the theme's own) plus any extra
    style, and do it again whenever the theme changes."""
    try:
        import shiboken6

        _TINTED[:] = [t for t in _TINTED if t[0] is not widget and shiboken6.isValid(t[0])]
    except ImportError:
        _TINTED[:] = [t for t in _TINTED if t[0] is not widget]
    _TINTED.append((widget, tone, extra))
    widget.setStyleSheet((f"color: {tone}; " if tone is not None else "") + (extra() if callable(extra) else extra))
    return widget


def retint() -> None:
    alive = []
    for widget, tone, extra in _TINTED:
        try:
            widget.setStyleSheet((f"color: {tone}; " if tone is not None else "") +
                                 (extra() if callable(extra) else extra))
            alive.append((widget, tone, extra))
        except RuntimeError:  # deleted with its window
            pass
    _TINTED[:] = alive


_BRUSHES: dict[int, int] = {}  # colour -> its Windows brush (kept: the window class holds it)


def fill_behind(window: QWidget) -> None:
    """Windows fills the strip a window grows by, while its edge is dragged,
    with the window class's brush (white) until Qt paints there. Make that
    the window's own background colour, so a resize never flashes white."""
    if sys.platform != "win32":
        return
    import ctypes

    colour = window._normalBackgroundColor() if hasattr(window, "_normalBackgroundColor") else window.palette().window().color()
    ref = colour.red() | colour.green() << 8 | colour.blue() << 16  # (a COLORREF: 0x00BBGGRR)
    try:
        user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
        if ref not in _BRUSHES:
            gdi32.CreateSolidBrush.restype = ctypes.c_void_p
            _BRUSHES[ref] = gdi32.CreateSolidBrush(ref)
        user32.SetClassLongPtrW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        user32.SetClassLongPtrW(int(window.winId()), -10, _BRUSHES[ref])  # GCLP_HBRBACKGROUND
        # Windows 11 fills what isn't painted yet light, unless told the window is dark (as Discord does).
        dark = ctypes.c_int(int(isDarkTheme()))
        ctypes.windll.dwmapi.DwmSetWindowAttribute(ctypes.c_void_p(int(window.winId())), 20,  # DWMWA_USE_IMMERSIVE_DARK_MODE
                                                   ctypes.byref(dark), ctypes.sizeof(dark))
    except (AttributeError, OSError) as exc:
        log.debug("Couldn't set the window's background brush: %s", exc)


_setting_theme = False  # inside _apply_theme's setTheme, which restyles everything once it's done


def _paint_aurora_backdrop(widget: QWidget) -> None:
    """Paint the midnight Aurora teal-indigo ambient mesh backdrop behind glass cards."""
    p = QPainter(widget)
    p.setRenderHint(QPainter.Antialiasing)
    w, h = float(widget.width()), float(widget.height())
    rect = QRectF(0, 0, w, h)
    dark = isDarkTheme()
    p.fillRect(rect, QColor("#080f1d" if dark else "#eaf1f8"))
    span = max(w, h, 640.0)
    blobs = (
        (0.14 * w, 0.16 * h, 0.56 * span,
         QColor(14, 116, 144, 108) if dark else QColor(56, 189, 248, 42)),
        (0.86 * w, 0.22 * h, 0.54 * span,
         QColor(79, 70, 229, 86) if dark else QColor(168, 85, 247, 28)),
        (0.50 * w, 0.88 * h, 0.52 * span,
         QColor(15, 118, 110, 74) if dark else QColor(45, 212, 191, 30)),
    )
    for cx, cy, radius, color in blobs:
        grad = QRadialGradient(QPointF(cx, cy), radius)
        grad.setColorAt(0.0, color)
        grad.setColorAt(1.0, QColor(color.red(), color.green(), color.blue(), 0))
        p.fillRect(rect, QBrush(grad))
    p.end()


def _parse_short_num(text: str) -> float:
    """Parse short loot displays like '4.82M', '42.6k', '1,250' into a float for ring scaling."""
    s = (text or "").strip().replace(",", "")
    if not s or s in ("—", "-"):
        return 0.0
    mult = 1.0
    if s[-1:].lower() == "k":
        mult, s = 1_000.0, s[:-1]
    elif s[-1:].lower() == "m":
        mult, s = 1_000_000.0, s[:-1]
    elif s[-1:].lower() == "b":
        mult, s = 1_000_000_000.0, s[:-1]
    try:
        return float(s) * mult
    except ValueError:
        return 0.0


def _estimate_left_fraction(left: str) -> float:
    """Estimate completion fraction [0.14..0.95] from countdown strings like '3d 4h' or '18h'."""
    hours = 0.0
    for token in (left or "").split():
        try:
            if token.endswith("d"):
                hours += float(token[:-1]) * 24.0
            elif token.endswith("h"):
                hours += float(token[:-1])
            elif token.endswith("m"):
                hours += float(token[:-1]) / 60.0
        except ValueError:
            pass
    if hours <= 0:
        return 0.92
    return max(0.14, min(0.95, 1.0 - min(hours, 216.0) / 240.0))


class _RingValueLabel(QLabel):
    """Hidden label mirroring setText/text onto an AuroraRingGauge donut."""

    def __init__(self, ring: AuroraRingGauge, scale: float, text: str = "0"):
        super().__init__(text)
        self._ring = ring
        self._scale = scale
        self.hide()
        self.setText(text)

    def setText(self, text: str) -> None:
        super().setText(text)
        num = _parse_short_num(text)
        self._ring.set_value(text, 0.08 if num <= 0 else min(0.96, max(0.18, num / self._scale)))


class AuroraRingGauge(QWidget):
    """Smooth antialiased circular donut gauge with optional resource dot & label."""

    def __init__(self, colour: Any, label: str = "", diameter: int = 104, stroke: int = 8,
                 fraction: float = 0.72, show_label: bool = True, parent: QWidget | None = None):
        super().__init__(parent)
        self._colour = colour
        self._label = label
        self._diameter = diameter
        self._stroke = stroke
        self._fraction = max(0.04, min(1.0, fraction))
        self._text = "0"
        self._show_label = show_label
        extra_h = 24 if (show_label and label) else 0
        self.setFixedSize(max(diameter + 8, 30), diameter + extra_h)

    def set_value(self, text: str, fraction: float | None = None) -> None:
        self._text = text
        if fraction is not None:
            self._fraction = max(0.04, min(1.0, float(fraction)))
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        dark = isDarkTheme()
        col = QColor(str(self._colour))
        d = float(self._diameter)
        pad = self._stroke / 2.0 + 3.0
        left = (self.width() - d) / 2.0
        arc_rect = QRectF(left + pad, pad, d - 2 * pad, d - 2 * pad)

        track = QPen(QColor(148, 163, 184, 38 if dark else 52), self._stroke, Qt.SolidLine, Qt.RoundCap)
        p.setPen(track)
        p.drawArc(arc_rect, 225 * 16, -270 * 16)

        glow_col = QColor(col)
        glow_col.setAlpha(60 if dark else 45)
        p.setPen(QPen(glow_col, self._stroke + 4, Qt.SolidLine, Qt.RoundCap))
        span_deg = round(-270 * self._fraction)
        p.drawArc(arc_rect, 225 * 16, span_deg * 16)

        p.setPen(QPen(col, self._stroke, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(arc_rect, 225 * 16, span_deg * 16)

        fam = self.font().family()
        p.setPen(QColor("#f8fafc" if dark else "#0f172a"))
        val_font = QFont(fam, 14 if self._diameter >= 90 else 8, QFont.Bold)
        p.setFont(val_font)
        p.drawText(arc_rect, Qt.AlignCenter, self._text)

        if self._show_label and self._label:
            lbl_y = d + 2
            lbl_font = QFont(fam, 9, QFont.Normal)
            p.setFont(lbl_font)
            fm = QFontMetrics(lbl_font)
            tw = fm.horizontalAdvance(self._label)
            dot_r = 4.0
            total_w = dot_r * 2 + 6 + tw
            sx = (self.width() - total_w) / 2.0
            p.setPen(Qt.NoPen)
            p.setBrush(col)
            p.drawEllipse(QPointF(sx + dot_r, lbl_y + 9), dot_r, dot_r)
            p.setPen(QColor("#cbd5e1" if dark else "#334155"))
            p.drawText(QRectF(sx + dot_r * 2 + 6, lbl_y, tw + 4, 20), Qt.AlignVCenter | Qt.AlignLeft, self._label)
        p.end()


class ScoutRadarCanvas(QWidget):
    """Dark translucent scout target canvas showing the latest village capture or radar grid."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._pixmap: QPixmap | None = None
        self.setMinimumHeight(148)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_frame(self, frame: np.ndarray | None) -> None:
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            self._pixmap = None
            self.update()
            return
        rgb = frame[:, :, ::-1].copy() if frame.ndim == 3 and frame.shape[2] >= 3 else frame
        h, w = rgb.shape[:2]
        fmt = QImage.Format_RGB888 if rgb.ndim == 3 else QImage.Format_Grayscale8
        img = QImage(rgb.data, w, h, rgb.strides[0], fmt)
        self._pixmap = QPixmap.fromImage(img.copy())
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        dark = isDarkTheme()
        r = QRectF(0.5, 0.5, self.width() - 1.0, self.height() - 1.0)
        clip = QPainterPath()
        clip.addRoundedRect(r, 14, 14)
        p.setClipPath(clip)

        bg = QLinearGradient(0, 0, self.width(), self.height())
        bg.setColorAt(0.0, QColor("#081322" if dark else "#dce8f5"))
        bg.setColorAt(1.0, QColor("#0d1d33" if dark else "#e7eff8"))
        p.fillPath(clip, bg)

        if self._pixmap is not None and not self._pixmap.isNull():
            scaled = self._pixmap.scaled(self.size(), Qt.KeepAspectRatioByExpanding, Qt.SmoothTransformation)
            ox = (scaled.width() - self.width()) // 2
            oy = (scaled.height() - self.height()) // 2
            p.drawPixmap(0, 0, scaled, ox, oy, self.width(), self.height())
            vignette = QRadialGradient(QPointF(self.width() * 0.5, self.height() * 0.5),
                                       max(self.width(), self.height()) * 0.65)
            vignette.setColorAt(0.4, QColor(8, 15, 29, 25))
            vignette.setColorAt(1.0, QColor(8, 15, 29, 130))
            p.fillPath(clip, vignette)
        else:
            # Crisp isometric tactical radar grid blueprint
            grid_pen = QPen(QColor(56, 189, 248, 28 if dark else 55), 1.0)
            p.setPen(grid_pen)
            cx, cy = self.width() / 2.0, self.height() / 2.0
            for rad in (28, 56, 88, 124):
                p.drawEllipse(QPointF(cx, cy), rad * 1.45, rad * 0.85)
            for k in range(-4, 5):
                off = k * 28.0
                p.drawLine(QPointF(cx + off - 90, cy - 55), QPointF(cx + off + 90, cy + 55))
                p.drawLine(QPointF(cx + off + 90, cy - 55), QPointF(cx + off - 90, cy + 55))
            p.setPen(QPen(QColor(56, 189, 248, 145), 1.5))
            p.drawEllipse(QPointF(cx, cy), 14, 14)
            p.drawLine(QPointF(cx - 22, cy), QPointF(cx + 22, cy))
            p.drawLine(QPointF(cx, cy - 22), QPointF(cx, cy + 22))
            p.setPen(Qt.NoPen)
            p.setBrush(QColor("#fbbf24"))
            p.drawEllipse(QPointF(cx - 52, cy - 18), 4.5, 4.5)
            p.setBrush(QColor("#c084fc"))
            p.drawEllipse(QPointF(cx + 58, cy + 12), 4.5, 4.5)
            p.setBrush(QColor("#38bdf8"))
            p.drawEllipse(QPointF(cx + 6, cy - 34), 4.5, 4.5)

        p.setClipping(False)
        p.setBrush(Qt.NoBrush)
        p.setPen(QPen(QColor(148, 203, 248, 45 if dark else 65), 1.0))
        p.drawPath(clip)
        p.end()


def _stacked_qss(dark: bool) -> str:
    """Aurora Glassmorphism OS frosted surfaces, top pill dock, KPI tiles, and scrollbars."""
    line = LINE.dark if dark else LINE.light
    tile = TILE_BG.dark if dark else TILE_BG.light
    log_bg = LOG_BG.dark if dark else LOG_BG.light
    card_bg = "rgba(18,29,48,0.72)" if dark else "rgba(255,255,255,0.80)"
    card_hover = "rgba(56,189,248,0.36)" if dark else "rgba(2,132,199,0.32)"
    dock_bg = "rgba(15,25,43,0.78)" if dark else "rgba(255,255,255,0.86)"
    pill_fg = "#cbd5e1" if dark else "#334155"
    pill_hover = "rgba(56,189,248,0.10)" if dark else "rgba(2,132,199,0.08)"
    pill_active_bg = "rgba(56,189,248,0.16)" if dark else "rgba(2,132,199,0.12)"
    pill_active_fg = "#e0f2fe" if dark else "#0369a1"
    scroll = "rgba(148,163,184,0.24)" if dark else "rgba(15,23,42,0.22)"
    scroll_hover = "rgba(56,189,248,0.48)" if dark else "rgba(2,132,199,0.42)"
    return f"""
    QStackedWidget, QScrollArea {{
        background: transparent;
        border: none;
    }}
    ElevatedCardWidget, SimpleCardWidget {{
        background-color: {card_bg};
        border: 1px solid {line};
        border-radius: {CARD_RADIUS}px;
    }}
    QFrame#auroraDock {{
        background-color: {dock_bg};
        border: 1px solid {line};
        border-radius: 20px;
    }}
    QPushButton#auroraNavPill {{
        background: transparent;
        color: {pill_fg};
        border: 1px solid transparent;
        border-radius: 14px;
        padding: 5px 13px;
        font-size: 13px;
        font-weight: 500;
    }}
    QPushButton#auroraNavPill:hover {{
        background: {pill_hover};
        border: 1px solid {line};
    }}
    QPushButton#auroraNavPill[active="true"] {{
        background: {pill_active_bg};
        color: {pill_active_fg};
        border: 1px solid rgba(56, 189, 248, 0.62);
        font-weight: 600;
    }}
    PushButton#auroraPreset {{
        background: {tile};
        border: 1px solid {line};
        border-radius: 12px;
        padding: 9px 14px;
        text-align: left;
        font-weight: 500;
    }}
    PushButton#auroraPreset:hover {{
        border: 1px solid {card_hover};
        background: {pill_hover};
    }}
    QFrame#kpiTile, QFrame#upgradeTile {{
        background: {tile};
        border: 1px solid {line};
        border-radius: 13px;
    }}
    QFrame#kpiTile:hover, QFrame#upgradeTile:hover {{
        border: 1px solid {card_hover};
    }}
    QFrame#chartCard {{
        background: {card_bg};
        border: 1px solid {line};
        border-radius: {CARD_RADIUS}px;
    }}
    PlainTextEdit#logView {{
        background: {log_bg};
        border: 1px solid {line};
        border-radius: 13px;
        padding: 8px 10px;
    }}
    QScrollBar:vertical {{
        background: transparent;
        width: 7px;
        margin: 2px 1px;
    }}
    QScrollBar::handle:vertical {{
        background: {scroll};
        border-radius: 3px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {scroll_hover};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
    }}
    """


def _sync_accent() -> None:
    """Fluent's accent to the theme now showing. Every restyle takes seconds
    (every widget of every window), so there's one only when the accent
    changes and setTheme isn't about to do one anyway."""
    colour = QColor(str(ACCENT))
    if qconfig.get(qconfig.themeColor) == colour:
        return
    if _setting_theme:
        qconfig.set(qconfig.themeColor, colour, save=False)
    else:
        setThemeColor(colour)
# Top-level pages, most used first; Ctrl+1... follow this order.
PAGES = ("Dashboard", "Home village", "Builder base", "Wars & raids", "When to play", "Like a person", "History",
         "Advanced")


class _OneLineFormatter(logging.Formatter):
    """A record's line, without the traceback farmbot.log gets: the window
    shows what happened, the file how."""

    def format(self, record: logging.LogRecord) -> str:
        saved = record.exc_info, record.exc_text, record.stack_info
        record.exc_info = record.exc_text = record.stack_info = None
        try:
            return super().format(record)
        finally:
            record.exc_info, record.exc_text, record.stack_info = saved


class _QueueLogHandler(logging.Handler):
    """A window's log: its farm's lines (farm 1's window also shows the lines
    of no farm in particular)."""

    def __init__(self, events: queue.Queue, farm: int = 1):
        super().__init__()
        self.events = events
        self.farm = farm
        self.setFormatter(_OneLineFormatter("%(asctime)s  %(message)s", "%H:%M:%S"))

    def emit(self, record: logging.LogRecord) -> None:
        if getattr(record, "file_only", False):  # details for farmbot.log, not the window
            return
        if (getattr(record, "farm", 0) or 1) != self.farm:  # another farm's
            return
        self.events.put(("log", (record.levelno, self.format(record), getattr(record, diag.SETTING_LINKS, ()))))


# ====================================================================== bindings
class Binding:
    """Connects one config path to a widget: read, write, and change signal."""

    def __init__(self, get: Callable[[], Any], set_: Callable[[Any], None], connect: Callable[[Callable], None],
                 widgets: list[QWidget], enable: Callable[[bool], None] | None = None):
        self.get, self.connect, self.widgets = get, connect, widgets
        self._set = set_
        self._enable = enable
        self._after_set: list[Callable[[], None]] = []

    def set(self, value: Any) -> None:
        """Shows ``value``, then runs what was asked for after a set
        (:meth:`after_set`): a summary or what shows, kept up to date when
        a value is put in by the program (no change signal then)."""
        self._set(value)
        for after in self._after_set:
            after()

    def after_set(self, after: Callable[[], None]) -> None:
        self._after_set.append(after)

    def enable(self, on: bool) -> None:
        if self._enable is not None:
            self._enable(on)
            return
        for w in self.widgets:
            w.setEnabled(on)


def bind_switch(w: SwitchButton) -> Binding:
    w.setOnText("On")
    w.setOffText("Off")
    return Binding(w.isChecked, lambda v: w.setChecked(bool(v)), w.checkedChanged.connect, [w])


def bind_line(w: LineEdit) -> Binding:
    return Binding(w.text, lambda v: w.setText(str(v)), w.textChanged.connect, [w])


def with_commas(w: LineEdit) -> LineEdit:
    """Group a plain number's digits as it's typed (10000000 → 10,000,000),
    the cursor staying by the same digit, so an extra zero shows. Shorthand
    like 1.5m or 500k is left as typed."""

    def regroup(text: str) -> None:
        plain = text.replace(",", "")
        # A leading 0 (the first digit just deleted, to type another) is left as it is.
        if not plain.isdigit() or (plain[0] == "0" and len(plain) > 1) or (grouped := f"{int(plain):,}") == text:
            return
        after = sum(c.isdigit() for c in text[w.cursorPosition():])  # digits right of the cursor
        w.setText(grouped)
        pos = len(grouped)
        while after:
            pos -= 1
            after -= grouped[pos].isdigit()
        w.setCursorPosition(pos)

    w.textEdited.connect(regroup)
    return w


def bind_combo(w: EditableComboBox) -> Binding:
    return Binding(w.currentText, lambda v: w.setText(str(v)), w.currentTextChanged.connect, [w])


def bind_choice(w: ComboBox, labels: dict[str, str]) -> Binding:
    """A fixed dropdown ↔ a value; ``labels`` maps values to the text shown."""
    values = list(labels)
    for value in values:
        w.addItem(labels[value])

    def set_(value: Any) -> None:
        key = str(value)
        if key in values:
            w.setCurrentIndex(values.index(key))

    binding = Binding(lambda: values[max(w.currentIndex(), 0)], set_, w.currentIndexChanged.connect, [w])
    binding.choices = dict(labels)  # (what a sentence may set it to: farmbot/aicommand.py)
    return binding


def _fade(w: QWidget, on: bool) -> None:
    if on and not isinstance(w.graphicsEffect(), QGraphicsOpacityEffect):
        effect = QGraphicsOpacityEffect(w)
        effect.setOpacity(0.35)
        w.setGraphicsEffect(effect)
    elif not on and w.graphicsEffect() is not None:
        w.setGraphicsEffect(None)


def _fade_in(w: QWidget, ms: int = 160, start: float = 0.0) -> None:
    """Fade ``w`` in over ``ms`` (a tab just opened, a new bot state). Only
    while it runs: the effect is dropped after, so nothing is drawn twice."""
    if not w.isVisible() or w.graphicsEffect() is not None:
        return
    effect = QGraphicsOpacityEffect(w)
    effect.setOpacity(start)
    w.setGraphicsEffect(effect)
    animation = QPropertyAnimation(effect, b"opacity", effect)
    animation.setDuration(ms)
    animation.setStartValue(start)
    animation.setEndValue(1.0)
    animation.setEasingCurve(QEasingCurve.OutCubic)
    animation.finished.connect(lambda: w.graphicsEffect() is effect and w.setGraphicsEffect(None))
    animation.start()


class _ResizeWatch(QObject):
    def __init__(self, widget: QWidget, then: Callable[[], None]):
        super().__init__(widget)
        self.then = then
        widget.installEventFilter(self)

    def eventFilter(self, _obj, event) -> bool:
        if event.type() == QEvent.Resize:
            self.then()
        return False


def _on_resize(widget: QWidget, then: Callable[[], None]) -> None:
    """``then()`` each time ``widget`` changes size."""
    _ResizeWatch(widget, then)


class _OffFader(QObject):
    """Fluent's slider looks the same switched off: fade a control (and
    what's shown beside it) while it's off."""

    def __init__(self, *widgets: QWidget):
        super().__init__(widgets[0])
        for w in widgets:
            w.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.EnabledChange:
            _fade(obj, not obj.isEnabled())
        return False


class _SegmentFader(QObject):
    """Fluent's segments look the same switched off: fade the whole control
    when it's off (or what it's on is), or just the choices that are."""

    def __init__(self, w: SegmentedWidget):
        super().__init__(w)
        self.w = w
        for item in (w, *w.items.values()):
            item.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.EnabledChange:
            self.refresh()
        return False

    def refresh(self) -> None:
        on = self.w.isEnabled()
        _fade(self.w, not on)
        for item in self.w.items.values():
            _fade(item, on and not item.isEnabled())


def bind_segments(w: SegmentedWidget, keys: list[str] | dict[str, str]) -> Binding:
    """Segments ↔ a value; ``keys`` maps values to labels (or is a list of both)."""
    labels = keys if isinstance(keys, dict) else {k: k for k in keys}
    state = {"value": next(iter(labels))}
    callbacks: list[Callable] = []

    def chosen(key: str) -> None:
        state["value"] = key
        for cb in callbacks:
            cb()

    for key, label in labels.items():
        w.addItem(key, label, onClick=lambda _=False, k=key: chosen(k))
    w.fader = _SegmentFader(w)

    def set_(value: Any) -> None:
        key = str(value)
        state["value"] = key
        if key in labels:
            w.setCurrentItem(key)

    binding = Binding(lambda: state["value"], set_, callbacks.append, [w])
    binding.choices = dict(labels)  # (what a sentence may set it to: farmbot/aicommand.py)
    return binding


def card_title(card) -> str:
    """A setting card's title, whichever kind of card it is ("" without one)."""
    if card is None:
        return ""
    for holder in (card, getattr(card, "card", None)):
        label = getattr(holder, "titleLabel", None)
        if label is not None:
            return label.text()
    label = card.findChild(StrongBodyLabel)
    return label.text() if label is not None else ""


def tabular(label: QLabel) -> QLabel:
    """Digits all one width (Segoe UI's own differ: a 1 is narrower), so
    a number counting up doesn't shuffle sideways."""
    font = label.font()
    font.setFeature(QFont.Tag("tnum"), 1)
    label.setFont(font)
    return label


def toggle_button(*args) -> TogglePushButton:
    """A toggle button that shows it's on by bolder text as well as its
    colour."""
    b = TogglePushButton(*args)
    qss = "TogglePushButton:checked { font-weight: 600; }"
    setCustomStyleSheet(b, qss, qss)
    return b


TILE_HEIGHT = 40  # a level tile: "Lv 27" in its top-right corner, right above the name
TILE_PAD = 10  # each side of the name: the tile is as wide as its name, like a plain chip
NAME_PX, LEVEL_PX = 13, 10  # the name's and the level's text


class LevelTile(TogglePushButton):
    """A pick's chip that also shows its level, right above its name at its
    top-right ("Lv 18": its last level is kept for the maxed look, not
    shown). As wide as its name, as a plain chip is. A pick at its last level is marked in green (an
    outline and the level) and its name greyed, so it stands apart from
    what can still go up, and from a pick that's merely switched off."""

    def __init__(self, name: str):
        super().__init__()
        self.name = name
        self.level: int | None = None
        self.top: int | None = None
        self.maxed = False
        self.setAccessibleName(name)
        font = QFont(self.font())
        font.setPixelSize(NAME_PX)
        font.setWeight(QFont.DemiBold)  # (picked, it's bold: room for that)
        small = QFont(font)
        small.setPixelSize(LEVEL_PX)
        width = max(QFontMetrics(font).horizontalAdvance(name), QFontMetrics(small).horizontalAdvance("Lv 99"))
        self.setFixedSize(width + 2 * TILE_PAD, TILE_HEIGHT)

    def set_level(self, level: int | None, top: int | None, maxed: bool) -> None:
        if (level, top, maxed) != (self.level, self.top, self.maxed):
            self.level, self.top, self.maxed = level, top, maxed
            self.update()

    def level_text(self) -> str:
        if self.level is None:
            return ""
        return f"Lv {self.level}"

    def paintEvent(self, e) -> None:
        super().paintEvent(e)  # (the button itself; it has no text of its own)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        dark, on, enabled = isDarkTheme(), self.isChecked(), self.isEnabled()
        ink = QColor(0, 0, 0) if dark == on else QColor(255, 255, 255)  # (a picked tile has the accent behind it)
        marked = self.maxed and not on
        name_ink = QColor(str(MUTED)) if marked else QColor(ink)
        level_ink = QColor(str(GOOD)) if marked else QColor(ink)
        if not on and not self.maxed:
            level_ink.setAlphaF(0.65)
        if self.maxed:  # (picked too: the outline still says so)
            outline = QColor(str(GOOD))
            outline.setAlphaF(0.85 if enabled else 0.5)
            painter.setPen(QPen(outline, 1.5))
            painter.setBrush(Qt.NoBrush)
            painter.drawRoundedRect(self.rect().adjusted(1, 1, -1, -1), 5, 5)
        if not enabled and not marked:
            for c in (name_ink, level_ink):
                c.setAlphaF(c.alphaF() * 0.45)
        pad = TILE_PAD
        text = self.level_text()
        font = QFont(self.font())
        font.setPixelSize(NAME_PX)
        font.setWeight(QFont.DemiBold if on else QFont.Normal)
        name_h = QFontMetrics(font).height()
        # The level and the name under it, as one block in the tile's middle; no level
        # (no village data yet): the name alone in the middle.
        top = (self.height() - name_h) // 2
        if text:
            small = QFont(self.font())
            small.setPixelSize(LEVEL_PX)
            small.setWeight(QFont.DemiBold if self.maxed or on else QFont.Normal)
            level_h = QFontMetrics(small).height()
            top = (self.height() - level_h - name_h + 2) // 2
            painter.setFont(small)
            width = painter.fontMetrics().horizontalAdvance(text)
            painter.setPen(level_ink)
            painter.drawText(QRect(self.width() - pad - width, top, width, level_h), Qt.AlignRight | Qt.AlignVCenter, text)
            top += level_h - 2
        painter.setFont(font)
        painter.setPen(name_ink)
        painter.drawText(QRect(pad, top, self.width() - 2 * pad, name_h), Qt.AlignLeft | Qt.AlignVCenter, self.name)
        painter.end()


class UnitTile(LevelTile):
    """A unit's tile to donate: its housing space where an upgrade's tile
    shows its level ("20 space")."""

    def __init__(self, name: str, note: str):
        super().__init__(name)
        self.note = note
        font = QFont(self.font())
        font.setPixelSize(NAME_PX)
        font.setWeight(QFont.DemiBold)
        small = QFont(font)
        small.setPixelSize(LEVEL_PX)
        width = max(QFontMetrics(font).horizontalAdvance(name), QFontMetrics(small).horizontalAdvance(note))
        self.setFixedSize(width + 2 * TILE_PAD, TILE_HEIGHT)

    def level_text(self) -> str:
        return self.note


def count_text(count: int | None) -> str:
    """How many of a unit go to a request: as many as fit, or at most ``count``."""
    return "All that fit" if count is None else f"{count} at most"


def count_row(count: int | None, clicked: Callable[[TransparentPushButton], None],
              removed: Callable[[], None] | None = None) -> QWidget:
    """A row's controls in a list of units to donate, at its right end (its
    text shows through on the left, where a drag still moves the row): how
    many go (a click switches between all that fit and one at most), and
    with ``removed``, a cross that takes it off."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 4, 0)
    layout.setSpacing(0)
    layout.addStretch(1)
    button = TransparentPushButton(count_text(count))
    button.setFixedHeight(26)
    button.setToolTip("How many go to each request: all that fit, or one at most. Click to switch.")
    button.clicked.connect(lambda _=False: clicked(button))
    layout.addWidget(button)
    if removed is not None:
        cross = TransparentToolButton(FIF.CLOSE)
        cross.setFixedSize(26, 26)
        cross.setIconSize(QSize(10, 10))
        cross.setToolTip("Take it off")
        cross.clicked.connect(lambda _=False: removed())
        layout.addWidget(cross)
    return row


def next_count(count: int | None) -> int | None:
    """All that fit → one at most → all that fit (any other count → all that fit)."""
    return 1 if count is None else None


def _wrapping(label: QLabel) -> QLabel:
    label.setWordWrap(True)
    return label


def bind_unit_picker(w: ListWidget, units, has_picture: Callable[[str], bool]) -> Binding:
    """A tick-and-drag list of units ↔ the ticked names, in list order."""
    callbacks: list[Callable] = []

    def fill(chosen: list[str]) -> None:
        w.blockSignals(True)
        w.clear()
        order = [u for name in chosen for u in units if u.name == name] + [u for u in units if u.name not in chosen]
        for unit in order:
            text = f"{unit.name}  ·  {unit.housing} space" + ("" if has_picture(unit.name) else "  (no picture yet)")
            item = QListWidgetItem(text)
            item.setData(Qt.UserRole, unit.name)
            # Ticked by a click anywhere on the row (below), not only on the small box.
            item.setFlags((item.flags() | Qt.ItemIsDragEnabled) & ~Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if unit.name in chosen else Qt.Unchecked)
            w.addItem(item)
        w.blockSignals(False)

    def get() -> list[str]:
        return [w.item(i).data(Qt.UserRole) for i in range(w.count()) if w.item(i).checkState() == Qt.Checked]

    def changed(*_):
        for cb in callbacks:
            cb()

    def clicked(item: QListWidgetItem) -> None:
        # Ticked units gather at the top in the order they're ticked (the
        # order they're given in); unticked ones drop back below them.
        on = item.checkState() != Qt.Checked
        w.blockSignals(True)
        row = w.row(item)
        w.takeItem(row)
        ticked = sum(w.item(i).checkState() == Qt.Checked for i in range(w.count()))
        item.setCheckState(Qt.Checked if on else Qt.Unchecked)
        w.insertItem(ticked, item)
        w.setCurrentItem(item)
        w.blockSignals(False)
        changed()

    w.itemClicked.connect(clicked)
    w.itemChanged.connect(changed)
    w.model().rowsMoved.connect(changed)
    fill([])
    return Binding(get, fill, callbacks.append, [w])


ORDER_ROW = 34  # px a row of the picks' order takes (the list's look adds a little)
ORDER_ROWS = 6  # rows of the order shown at once; more scroll


class Picks:
    """Chips to pick with, and the picks in the order they go first (a list
    to drag, ORDER_ROWS high at most) ↔ the picked names, first to last. A
    chip picked goes to the bottom of the order. Picks with nothing left to
    upgrade (``set_done``) are greyed out: their chips can't be picked, and
    in the order they say so (they stay picked, for when there's more)."""

    def __init__(self, buttons: dict[str, TogglePushButton], order: ListWidget,
                 resized: Callable[[], None] = lambda: None, known: Iterable[str] | None = None,
                 counted: bool = False):
        self.buttons, self.order, self.resized = dict(buttons), order, resized
        # Counted (units to donate): how many of each pick go (None: as many as fit), switched
        # on its row; the binding then gives entries as a preset has them ("1 Super Wizard").
        self.counts: dict[str, int | None] | None = {} if counted else None
        # What can be picked: the chips' names, or (chips made later, see add_buttons) these.
        self.known = set(known) if known is not None else set(buttons)
        self.done: set[str] = set()
        self.why = ""
        self.busy: dict[str, tuple[str, str]] = {}  # name -> (a short note, a longer one): upgrading
        self.on = True
        self.callbacks: list[Callable] = []
        self.on_done: list[Callable] = []
        self.extra: list[QWidget] = []  # (more of its controls, on and off with it)
        # Each pick's level (and its last level, if known), for tiles that show it; those at their last.
        self.levels: dict[str, tuple[int, int | None]] = {}
        self.maxed: set[str] = set()
        self.hidden: set[str] = set()  # not unlocked (their chips hidden; see the picker's show_only)
        self.show_only: Callable[[set[str] | None], None] = lambda names: None
        for name, b in buttons.items():
            b.toggled.connect(lambda on, n=name: self._toggled(n, on))
        order.model().rowsMoved.connect(self._moved)
        self._show([])
        self.binding = Binding(self.entries if counted else self.names, self._set, self.callbacks.append,
                               [*buttons.values(), order], self.enable)

    def entries(self) -> list[str]:
        """The picks with their counts, as a preset has them: "1 Super Wizard", or "Dragon" (all that fit)."""
        counts = self.counts or {}
        return [f"{counts[n]} {n}" if counts.get(n) is not None else n for n in self.names()]

    def _count_clicked(self, name: str, button) -> None:
        self.counts[name] = next_count(self.counts.get(name))
        button.setText(count_text(self.counts[name]))  # (in place: the row stays as it is)
        self._changed()

    def add_buttons(self, buttons: dict[str, TogglePushButton]) -> None:
        """Chips made after the picks were set (when their card first opens)."""
        chosen = set(self.names())
        for name, b in buttons.items():
            self.buttons[name] = b
            self.known.add(name)
            b.setChecked(name in chosen)
            b.toggled.connect(lambda on, n=name: self._toggled(n, on))
        self.binding.widgets.extend(buttons.values())
        self.enable(self.on)
        self._paint_levels()

    def names(self) -> list[str]:
        return [self.order.item(i).data(Qt.UserRole) for i in range(self.order.count())]

    def _show(self, chosen: list[str]) -> None:
        order = self.order
        order.blockSignals(True)
        order.clear()
        for i, name in enumerate(chosen, 1):
            done = name in self.done
            short, long = self.busy.get(name, ("", ""))
            left = "  · maxed" if name in self.maxed else "  · nothing left"
            item = QListWidgetItem(f"{i}.  {name}" + (left if done else f"  · {short}" if short else ""))
            item.setData(Qt.UserRole, name)
            item.setSizeHint(QSize(0, ORDER_ROW))
            if done:
                item.setForeground(QColor(str(MUTED)))
                item.setToolTip(self.why)
            elif long:
                item.setToolTip(long)
            order.addItem(item)
            if self.counts is not None:
                order.setItemWidget(item, count_row(self.counts.get(name),
                                                    lambda button, n=name: self._count_clicked(n, button)))
        order.blockSignals(False)
        row = order.sizeHintForRow(0) if chosen else ORDER_ROW  # (the list's own look adds to a row)
        order.setFixedHeight(max(min(len(chosen), ORDER_ROWS), 1) * row + 2 * order.frameWidth() + 4)
        order.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded if len(chosen) > ORDER_ROWS
                                         else Qt.ScrollBarAlwaysOff)
        order.setVisible(bool(chosen))
        self.resized()

    def _changed(self) -> None:
        for cb in self.callbacks:
            cb()

    def _toggled(self, name: str, on: bool) -> None:
        if self.counts is not None and not on:
            self.counts.pop(name, None)  # (picked again: all that fit, as a new pick)
        self._show([n for n in self.names() if n != name] + ([name] if on else []))
        if name in self.done:
            self.enable(self.on)  # (taken off: greyed out now)
        self._changed()

    def _moved(self, *_) -> None:
        self._show(self.names())  # numbered again
        self._changed()

    def _set(self, chosen) -> None:
        if self.counts is not None:  # entries: "2 Valkyrie" → Valkyrie, at most 2
            from farmbot.castle import preset

            self.counts = preset(list(chosen or []))
            chosen = list(self.counts)
        chosen = [n for n in dict.fromkeys(chosen or []) if n in self.known]
        for name, b in self.buttons.items():
            b.blockSignals(True)
            b.setChecked(name in chosen)
            b.blockSignals(False)
        self._show(chosen)
        self.enable(self.on)

    def pick(self, names, on: bool) -> None:
        """All or None of a group: All only what can be picked (and is shown)."""
        for name in names:
            if (not on or (name not in self.done and name not in self.hidden)) and name in self.buttons:
                self.buttons[name].setChecked(on)

    def enable(self, on: bool) -> None:
        """A greyed-out pick that's picked can still be taken off."""
        self.on = on
        for name, b in self.buttons.items():
            b.setEnabled(on and (name not in self.done or b.isChecked()))
            b.setToolTip(self.why if name in self.done else "")
        for w in (self.order, *self.extra):
            w.setEnabled(on)

    def set_busy(self, busy: dict[str, tuple[str, str]]) -> None:
        """Picks being upgraded: name -> (a short note on its row, a longer one on its tooltip)."""
        if busy != self.busy:
            self.busy = dict(busy)
            self._show(self.names())

    def set_levels(self, levels: dict[str, tuple[int, int | None]], maxed: set[str]) -> None:
        """Each pick's level and last level (None: not known), and the ones
        at their last, for the tiles that show them."""
        if (levels, set(maxed)) != (self.levels, self.maxed):
            self.levels, self.maxed = dict(levels), set(maxed)
            self._paint_levels()
            self._show(self.names())

    def _paint_levels(self) -> None:
        for name, b in self.buttons.items():
            if isinstance(b, LevelTile):
                level, top = self.levels.get(name, (None, None))
                b.set_level(level, top, name in self.maxed)

    def set_done(self, done: set[str], why: str = "") -> None:
        """Greys out ``done`` (``why`` on their tooltips); all back with an empty set."""
        if (set(done), why) == (self.done, self.why):
            return
        self.done, self.why = set(done), why
        self.enable(self.on)
        self._show(self.names())
        for cb in self.on_done:
            cb()


def _busy_notes(village, which: str, choices: tuple[str, ...]) -> dict[str, tuple[str, str]]:
    """What's being upgraded of ``choices``, by the village data: name ->
    (a note for its row in the order, a longer one for its tooltip)."""
    now = time.time()
    out = {}
    doing = "researching" if which == "research" else "upgrading"
    for name, (n, total, end) in upgradable.busy(village, which, choices, now).items():
        part = f"{n}/{total}, " if total > 1 else ""
        if end is None:
            short, long = f"{part}done by now", f"Done by now: {doing} when the village data was read"
        else:
            at = datetime.fromtimestamp(end)
            short = f"{part}{upgradable.time_left(end - now)} left"
            what = f"{n} of {total} {doing}" if total > 1 else doing.capitalize()
            long = f"{what}: the first done {at:%a %H:%M} (by the village data, read once a day)"
        out[name] = (short, long)
    return out


def bind_picks(buttons: dict[str, TogglePushButton], order: ListWidget,
               resized: Callable[[], None] = lambda: None) -> Binding:
    return Picks(buttons, order, resized).binding


def _summarised(binding: Binding, header, empty: str = "None picked",
                summary: Callable[[list[str]], str] | None = None) -> Binding:
    """``binding`` with what's picked shown on a closed list's header
    (``empty`` says what happens when nothing is; ``summary``, if given,
    says it all)."""
    def show(*_):
        names = binding.get()
        header.setContent(summary(names) if summary else ", ".join(names) if names else empty)

    def set_(value) -> None:
        binding.set(value)
        show()

    binding.connect(show)
    show()
    return Binding(binding.get, set_, binding.connect, binding.widgets, binding._enable)


def bind_presets(edits: dict[str, LineEdit]) -> Binding:
    """One line per Clan Castle level ↔ ``{level: "2 Valkyrie, 1 Wizard"}``."""
    def set_(value) -> None:
        for level, edit in edits.items():
            edit.setText(str(value.get(level, "")))

    return Binding(lambda: {level: edit.text() for level, edit in edits.items()}, set_,
                   lambda cb: [edit.textChanged.connect(cb) for edit in edits.values()], list(edits.values()))


ARMY_ROWS = 8  # a level's army: rows shown at once; more scroll


class NumberButton(TogglePushButton):
    """A narrow toggle with a number in its middle (Fluent's padding cut "15" off a narrow one)."""

    def __init__(self, number: str):
        super().__init__()
        self.number = number
        self.setAccessibleName(number)

    def paintEvent(self, e) -> None:
        super().paintEvent(e)
        painter = QPainter(self)
        on = self.isChecked()
        ink = QColor(0, 0, 0) if isDarkTheme() == on else QColor(255, 255, 255)
        if not self.isEnabled():
            ink.setAlphaF(0.45)
        font = QFont(self.font())
        font.setPixelSize(NAME_PX)
        font.setWeight(QFont.DemiBold if on else QFont.Normal)
        painter.setFont(font)
        painter.setPen(ink)
        painter.drawText(self.rect(), Qt.AlignCenter, self.number)
        painter.end()


class CastleArmies(QWidget):
    """The army for each Clan Castle level, one level at a time: a button
    per level, the room that level has, and its units first to last (each
    all that fit or at most some; drag to change the order), to add to and
    copy to the levels above. ↔ ``{level: "1 Super Yeti, Dragon"}``, as the
    form has the presets."""

    def __init__(self, castles, groups: dict[str, list]):
        super().__init__()
        self.castles = {str(c.level): c for c in castles}
        self.groups = groups  # heading -> its units, for the Add menu
        self.armies: dict[str, list[str]] = {level: [] for level in self.castles}
        self.level = list(self.castles)[-1]
        self.callbacks: list[Callable] = []
        self.resized: Callable[[], None] = lambda: None  # (its height may have changed)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        levels = QWidget()
        flow = FlowLayout(levels, needAni=False)
        flow.setContentsMargins(0, 0, 0, 0)
        flow.setHorizontalSpacing(4)
        flow.setVerticalSpacing(4)
        self.level_buttons: dict[str, TogglePushButton] = {}
        for level in self.castles:
            b = NumberButton(level)
            b.setFixedSize(36, 30)  # (all fifteen on one row in the smallest window)
            b.setToolTip(f"Clan Castle level {level}")
            b.clicked.connect(lambda _=False, lv=level: self.show_level(lv))
            flow.addWidget(b)
            self.level_buttons[level] = b
        layout.addWidget(levels)
        self.room = _muted(_wrapping(CaptionLabel("")))
        layout.addWidget(self.room)
        self.list = ListWidget()
        self.list.setDragDropMode(ListWidget.InternalMove)
        self.list.setMaximumWidth(460)  # (each count near its unit's name)
        self.list.model().rowsMoved.connect(self._moved)
        layout.addWidget(self.list)
        self.none = _muted(_wrapping(CaptionLabel(
            "No units for this level: its requests get only what Fill the rest gives, if it's on.")))
        layout.addWidget(self.none)
        row = QHBoxLayout()
        row.setSpacing(8)
        self.add_button = PushButton(FIF.ADD, "Add a unit")
        self.add_button.clicked.connect(self._add_menu)
        self.copy_button = PushButton(FIF.COPY, "Copy to the levels above")
        self.copy_button.setToolTip("Gives every higher level this level's army (theirs is replaced)")
        self.copy_button.clicked.connect(self._copy_up)
        self.copied = _muted(CaptionLabel(""))
        row.addWidget(self.add_button)
        row.addWidget(self.copy_button)
        row.addWidget(self.copied)
        row.addStretch(1)
        layout.addLayout(row)
        self.show_level(self.level)

    # -- the binding
    def get(self) -> dict[str, str]:
        return {level: ", ".join(entries) for level, entries in self.armies.items()}

    def set(self, value) -> None:
        value = value or {}
        for level in self.castles:
            text = value.get(level, "")
            entries = text if isinstance(text, list) else str(text).split(",")
            self.armies[level] = [e.strip() for e in entries if str(e).strip()]
        self.show_level(self.level)

    def binding(self) -> Binding:
        return Binding(self.get, self.set, self.callbacks.append,
                       [self.list, self.add_button, self.copy_button, *self.level_buttons.values()])

    def _changed(self) -> None:
        for cb in self.callbacks:
            cb()

    # -- what's shown
    def show_level(self, level: str) -> None:
        from farmbot.castle import parse_entry

        self.level = level
        for lv, b in self.level_buttons.items():
            b.setChecked(lv == level)
        c = self.castles[level]
        spells = f"{c.spells} spell space" if c.spells else "no spells"
        siege = f"{c.siege} siege machine{'s' * (c.siege > 1)}" if c.siege else "no siege machines"
        self.room.setText(f"Level {level}: room for {c.troops} troop space, {spells}, {siege}. "
                          f"Units donated come at level {c.lab_cap} at most.")
        self.copy_button.setEnabled(level != list(self.castles)[-1] and self.isEnabled())
        self.copied.setText("")
        entries = self.armies[level]
        lst = self.list
        lst.blockSignals(True)
        lst.clear()
        for i, entry in enumerate(entries, 1):
            parsed = parse_entry(entry)
            name, count = parsed or (entry, None)
            item = QListWidgetItem(f"{i}.  {name}" + ("" if parsed else "  · not a unit"))
            item.setData(Qt.UserRole, entry)
            item.setSizeHint(QSize(0, ORDER_ROW))
            lst.addItem(item)
            lst.setItemWidget(item, count_row(count, lambda button, it=item: self._count_clicked(it, button),
                                              lambda it=item: QTimer.singleShot(0, self, lambda: self._remove(it))))
        lst.blockSignals(False)
        row = lst.sizeHintForRow(0) if entries else ORDER_ROW
        lst.setFixedHeight(max(min(len(entries), ARMY_ROWS), 1) * row + 2 * lst.frameWidth() + 4)
        lst.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded if len(entries) > ARMY_ROWS else Qt.ScrollBarAlwaysOff)
        lst.setVisible(bool(entries))
        self.none.setVisible(not entries)
        self.resized()

    def _entries_shown(self) -> list[str]:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]

    def _moved(self, *_) -> None:
        self.armies[self.level] = self._entries_shown()
        self.show_level(self.level)  # (numbered again)
        self._changed()

    def _count_clicked(self, item: QListWidgetItem, button) -> None:
        from farmbot.castle import parse_entry

        parsed = parse_entry(item.data(Qt.UserRole))
        if parsed is None:
            return
        name, count = parsed
        count = next_count(count)
        item.setData(Qt.UserRole, name if count is None else f"{count} {name}")
        button.setText(count_text(count))  # (in place: the row stays as it is)
        self.armies[self.level] = self._entries_shown()
        self._changed()

    def _remove(self, item: QListWidgetItem) -> None:
        row = self.list.row(item)
        if row < 0:
            return
        entries = self._entries_shown()
        del entries[row]
        self.armies[self.level] = entries
        self.show_level(self.level)
        self._changed()

    def _add(self, name: str) -> None:
        self.armies[self.level] = [*self.armies[self.level], name]
        self.show_level(self.level)
        self._changed()

    def _add_menu(self) -> None:
        """The units by kind, each saying its space; the ones in this level's army
        already, and a kind this level has no room for, greyed out."""
        from farmbot.castle import parse_entry

        c = self.castles[self.level]
        had = {p[0] for p in map(parse_entry, self.armies[self.level]) if p}
        menu = RoundMenu(parent=self)
        for heading, units in self.groups.items():
            room = {"spell": c.spells, "siege": c.siege}.get(units[0].kind, c.troops) if units else 0
            sub = RoundMenu(heading if room else f"{heading} (no room at this level)", menu)
            for unit in units:
                action = Action(f"{unit.name}  ·  {unit.housing} space")
                action.setEnabled(bool(room) and unit.name not in had)
                action.triggered.connect(lambda _=False, n=unit.name: self._add(n))
                sub.addAction(action)
            sub.setEnabled(bool(room))
            menu.addMenu(sub)
        menu.exec(self.add_button.mapToGlobal(QPoint(0, self.add_button.height() + 2)))

    def _copy_up(self) -> None:
        levels = list(self.castles)
        above = levels[levels.index(self.level) + 1:]
        for level in above:
            self.armies[level] = list(self.armies[self.level])
        self._changed()
        self.copied.setText(f"Copied to level {above[0]}" if len(above) == 1
                            else f"Copied to levels {above[0]}–{above[-1]}")


def bind_toggles(buttons: dict[Any, TogglePushButton]) -> Binding:
    """A set of toggle buttons ↔ a list of the keys that are on."""
    return Binding(
        lambda: [k for k, b in buttons.items() if b.isChecked()],
        lambda values: [b.setChecked(k in values) for k, b in buttons.items()],
        lambda cb: [b.toggled.connect(cb) for b in buttons.values()],
        list(buttons.values()),
    )


# ====================================================================== pages
class LockBanner(SimpleCardWidget):
    """At the top of a page or tab: what this account's Town Hall hasn't
    unlocked there yet. Hidden while there's nothing to say."""

    def __init__(self):
        super().__init__()
        line = QHBoxLayout(self)
        line.setContentsMargins(16, 12, 16, 12)
        line.setSpacing(12)
        icon = IconWidget(FIF.INFO)
        icon.setFixedSize(20, 20)
        line.addWidget(icon, 0, Qt.AlignTop)
        self.label = BodyLabel("")
        self.label.setWordWrap(True)
        tint(self.label, WARN)
        line.addWidget(self.label, 1)
        self.hide()

    def show_text(self, text: str) -> None:
        self.label.setText(text)
        self.setVisible(bool(text))


def badged(group: SettingCardGroup, badge: str = "Beta") -> SettingCardGroup:
    """``group`` with ``badge`` in a pill after its title (as a page's)."""
    head = QHBoxLayout()
    head.setSpacing(10)
    group.vBoxLayout.removeWidget(group.titleLabel)
    head.addWidget(group.titleLabel)
    group.badge = QLabel(badge, group)
    tint(group.badge, ON_ACCENT, lambda: f"background: {ACCENT}; border-radius: 8px; padding: 1px 10px; "
                                         "font-size: 12px; font-weight: 600;")
    head.addWidget(group.badge, 0, Qt.AlignVCenter)
    head.addStretch(1)
    group.vBoxLayout.insertLayout(0, head)
    return group


WHEEL_LINE_PX = 33  # one of Windows' "lines to scroll" per wheel notch (3 by default: about 100 px)
WHEEL_SETTLE_MS = 180  # a notch's glide: done well before the next turn of the wheel


class WheelScroll(QObject):
    """How a page follows the mouse wheel and touchpad, the same in every
    scrolling part of the window (pages, the tour, What's new). Fluent's own
    glided 120 px over half a second a notch, and went on from where it last
    aimed, not where the page was: after the window moved a page itself (a
    card scrolled into view, Tab, the battle view), the next notch jumped
    back. Here a notch goes Windows' lines-per-notch from where the page is,
    and settles quickly; a touchpad's small steps are followed as they come."""

    def __init__(self, area):
        super().__init__(area)
        self.bar = area.verticalScrollBar()
        self.target = 0
        self.placed = None  # the value the glide last set (anything else: the page was moved meanwhile)
        self.glide = QVariantAnimation(self)
        self.glide.setEasingCurve(QEasingCurve.OutCubic)
        self.glide.setDuration(WHEEL_SETTLE_MS)
        self.glide.valueChanged.connect(self._place)
        area.viewport().installEventFilter(self)  # (after Fluent's own: this one sees the wheel first)

    def _place(self, value) -> None:
        self.placed = round(value)
        self.bar.setValue(self.placed)

    @staticmethod
    def notch(page_step: int) -> float:
        """How far one notch scrolls: Windows' "lines to scroll at a time", or a
        screenful when it's set to "one screen at a time"."""
        lines = QApplication.wheelScrollLines()
        return page_step if lines <= 0 or lines >= 100 else lines * WHEEL_LINE_PX

    def eventFilter(self, obj, event) -> bool:
        if event.type() != QEvent.Wheel or event.modifiers() & (Qt.ControlModifier | Qt.ShiftModifier):
            return False
        turned, pixels = event.angleDelta().y(), event.pixelDelta().y()
        if not turned and not pixels:
            return False  # (sideways)
        bar = self.bar
        if ((turned or pixels) < 0 and bar.value() >= bar.maximum()) or \
                ((turned or pixels) > 0 and bar.value() <= bar.minimum()):
            return False  # at its end: what's around it scrolls instead
        gliding = self.glide.state() == QAbstractAnimation.Running and bar.value() == self.placed
        if pixels or turned % 120:  # a touchpad (or a free-spinning wheel): followed step by step
            self.glide.stop()
            bar.setValue(bar.value() - (pixels or round(turned / 120 * self.notch(bar.pageStep()))))
        else:
            start = self.target if gliding else bar.value()
            self.target = max(bar.minimum(), min(bar.maximum(), round(start - turned / 120 * self.notch(bar.pageStep()))))
            self.glide.stop()
            self.glide.setStartValue(bar.value())
            self.glide.setEndValue(self.target)
            self.glide.start()
        event.accept()
        return True


class Page(SmoothScrollArea):
    """A scrolling page of setting groups. Without a title it's the body of
    a tab (the tabbed page above it shows the title)."""

    def __init__(self, name: str, title: str = "", subtitle: str = "", badge: str = ""):
        super().__init__()
        WheelScroll(self)
        self.setObjectName(name)
        self.setWidgetResizable(True)
        self.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        self.viewport().setStyleSheet("background: transparent;")
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        self.layout_ = QVBoxLayout(body)
        # (less room above and between than Fluent's usual, a tab's body least: pages fit without scrolling)
        self.layout_.setContentsMargins(*((20, 12, 20, 18) if title else (20, 0, 20, 4)))
        self.layout_.setSpacing(14 if title else 10)
        self.bottom = self.layout_.contentsMargins().bottom()  # (when it all fits)
        self.verticalScrollBar().rangeChanged.connect(self._room_at_end)
        self.layout_.setAlignment(Qt.AlignTop)
        if title and badge:  # e.g. "Beta", in a pill after the title
            head = QHBoxLayout()
            head.setSpacing(12)
            head.addWidget(TitleLabel(title))
            self.badge = QLabel(badge)
            tint(self.badge, ON_ACCENT, lambda: f"background: {ACCENT}; border-radius: 9px; padding: 2px 12px; "
                                                "font-size: 14px; font-weight: 600;")
            head.addWidget(self.badge, 0, Qt.AlignVCenter)
            head.addStretch(1)
            self.layout_.addLayout(head)
        elif title:
            self.layout_.addWidget(TitleLabel(title))
        if subtitle:
            self.layout_.addWidget(_subtitle(subtitle))
        self._head = self.layout_.count()  # the title and subtitle: the notice goes after them
        self.banner: LockBanner | None = None
        self.setWidget(body)

    def add(self, widget: QWidget) -> QWidget:
        # A group of settings keeps its own height: on a page that fits, the room left over
        # goes under the last group, not into uneven gaps between them.
        self.layout_.addWidget(widget, 0, Qt.AlignTop if isinstance(widget, SettingCardGroup) else Qt.Alignment())
        return widget

    def show_lock(self, text: str, whole: bool = False) -> None:
        """``text`` in a notice at the top ("" hides it); ``whole``: everything
        below it greyed out too."""
        if self.banner is None:
            if not text:
                return
            self.banner = LockBanner()
            self.layout_.insertWidget(self._head, self.banner)
        self.banner.show_text(text)
        for i in range(self._head, self.layout_.count()):
            w = self.layout_.itemAt(i).widget()
            if w is not None and w is not self.banner:
                w.setEnabled(not (whole and text))

    END_ROOM = 40  # px under the last card of a page that scrolls: its end doesn't sit on the window's edge

    def _room_at_end(self, _low: int = 0, high: int = 0) -> None:
        """Room under the end of a page that scrolls, none added to one that
        fits (it would only make it scroll). Decided on how far it would
        scroll without the room, so adding it doesn't flip the decision."""
        margins = self.layout_.contentsMargins()
        overflow = high - (margins.bottom() - self.bottom)
        want = max(self.END_ROOM, self.bottom) if overflow > 0 else self.bottom
        if margins.bottom() != want:
            margins.setBottom(want)
            self.layout_.setContentsMargins(margins)


def _subtitle(text: str) -> BodyLabel:
    sub = BodyLabel(text)
    sub.setWordWrap(True)  # never wider than the window, however small
    sub.setTextColor(QColor(MUTED.light), QColor(MUTED.dark))
    return sub


class TabbedPage(QWidget):
    """A page whose settings are split over tabs, each a scrolling page."""

    def __init__(self, name: str, title: str, subtitle: str):
        super().__init__()
        self.setObjectName(name)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 20, 0, 0)  # (tighter than a plain page's: the tabs fit more)
        outer.setSpacing(8)
        head = QVBoxLayout()
        head.setContentsMargins(32, 0, 32, 0)
        head.setSpacing(6)
        head.addWidget(TitleLabel(title))
        head.addWidget(_subtitle(subtitle))
        self.banner = LockBanner()
        head.addWidget(self.banner)
        self.tabs = SegmentedWidget()
        head.addWidget(self.tabs, 0, Qt.AlignLeft)
        outer.addLayout(head)
        self.stack = QStackedWidget()
        outer.addWidget(self.stack, 1)
        self.tab_pages: dict[str, Page] = {}
        self.on_show: dict[str, Callable[[], None]] = {}  # a tab's: run each time it's shown
        # Tabs whose settings are made when first opened (or while nobody uses COCFARM): a page
        # with all its tabs made at once held the window up for seconds. ``builder`` runs the
        # making (the window's: it takes on the tab's settings as kept).
        self.unbuilt: dict[str, Callable[[Page], None]] = {}
        self.builder: Callable[[Callable[[], None]], None] = lambda make: make()

    def tab(self, key: str, label: str, intro: str = "", build: Callable[[Page], None] | None = None) -> Page:
        """A tab; its settings made by ``build`` when it's first shown (the
        first tab's at once)."""
        page = Page(f"{self.objectName()}-{key}", "", intro)
        self.tab_pages[key] = page
        self.stack.addWidget(page)
        # ("&&": a lone & would mark a shortcut key and not show)
        self.tabs.addItem(key, label.replace("&", "&&"), onClick=lambda _=False, k=key: self.show_tab(k))
        if build is not None:
            self.unbuilt[key] = build
        if len(self.tab_pages) == 1:
            self.show_tab(key)
        return page

    def build_tab(self, key: str) -> None:
        build = self.unbuilt.get(key)
        if build is not None:
            self.builder(lambda: build(self.tab_pages[key]))
            self.unbuilt.pop(key, None)  # (only once built: a build that failed is tried again)

    def show_tab(self, key: str) -> None:
        self.build_tab(key)
        new = self.tab_pages[key] is not self.stack.currentWidget()
        self.stack.setCurrentWidget(self.tab_pages[key])
        if new:
            _fade_in(self.tab_pages[key])
        self.tabs.setCurrentItem(key)
        if key in self.on_show:
            self.on_show[key]()

    def show_lock(self, text: str) -> None:
        """``text`` in a notice above the tabs, and every tab greyed out ("":
        neither). The tabs can still be looked through."""
        self.banner.show_text(text)
        self.stack.setEnabled(not text)


CARD_HEIGHT = 70  # a setting card's usual height
# Advanced settings shown only for the emulator picked (Advanced → Emulator).
EMULATOR_ONLY = {"device.ldplayer": "ldplayer", "device.ldplayer_index": "ldplayer", "device.mumu_index": "mumu",
                 "device.serial": "manual"}


def emulator_defaults() -> dict[str, dict[str, str]]:
    """Emulator -> setting -> what COCFARM sets it to, read from what each
    emulator's set-up writes (``farmbot/standard.py`` in its own terms)."""
    from farmbot import bluestacks, ldplayer, mumu

    m, b = mumu.WANTED, bluestacks.wanted_settings()
    ld = {flag: want for flag, (_key, want) in ldplayer.MODIFY.items()}
    off = lambda v: "off" if str(v).lower() in ("0", "false") else "on"
    return {
        "MuMu Player": {
            "Screen": f"{m['resolution_width.custom']} x {m['resolution_height.custom']}",
            "DPI": m["resolution_dpi.custom"],
            "Frame rate": f"{m['max_frame_rate']} FPS",
            "Vertical sync": off(m["vertical_sync"]),
            "High / adaptive FPS": off(m["dynamic_adjust_frame_rate"]),
            "CPU cores": m["performance_cpu.custom"],
            "Memory": f"{m['performance_mem.custom']} GB",
            "Phone": f"{m['phone_brand']} {m['phone_model']} ({m['phone_miit']})",
        },
        "LDPlayer": {
            "Screen": f"{standard.WIDTH} x {standard.HEIGHT}",
            "DPI": str(standard.DPI),
            "Frame rate": f"{ldplayer.CONFIG['basicSettings.fps']} FPS",
            "Vertical sync": off(ldplayer.CONFIG["basicSettings.verticalSync"]),
            "High / adaptive FPS": off(ldplayer.CONFIG["basicSettings.heightFrameRate"]),
            "CPU cores": str(ld["--cpu"]),
            "Memory": f"{ld['--memory'] / 1024:g} GB",
            "Phone": f"{ld['--manufacturer']} {ld['--model']}",
        },
        "BlueStacks": {
            "Screen": f"{b['fb_width']} x {b['fb_height']}",
            "DPI": str(b["dpi"]),
            "Frame rate": f"{b['max_fps']} FPS",
            "Vertical sync": off(b["enable_vsync"]),
            "High / adaptive FPS": off(b["enable_high_fps"]),
            "CPU cores": str(b["cpus"]),
            "Memory": f"{b['ram'] / 1024:g} GB",
            "Phone": f"{standard.BRAND} {standard.MODEL_NAME} ({standard.MODEL})",
        },
    }


NO_BUILDERS = -1  # "Builders to use" at 0: upgrades keep none busy (0 itself means all but one)


def _relayout_group(group: SettingCardGroup) -> None:
    """Re-place a group's cards after one changed height, and resize the group."""
    if group is None or not isinstance(group, SettingCardGroup):
        return
    try:
        import shiboken6

        if not shiboken6.isValid(group):  # (deleted with its page or farm since this was asked for)
            return
    except ImportError:
        pass
    group._relayout_due = False
    cards = group.cardLayout
    cards.setGeometry(cards.geometry())  # moves every card under the one above it
    height = group.layout().totalHeightForWidth(group.width()) if group.layout().hasHeightForWidth() else 0
    if height and (height != group.height() or height != group.minimumHeight()):
        group.setMinimumHeight(height)
        group.resize(group.width(), height)
    group.updateGeometry()


def _relayout_soon(group) -> None:
    """A relayout next turn, cancelled if the group is gone by then: the
    receiver form of QTimer.singleShot (a page rebuilt, a farm removed)."""
    if group is not None:
        QTimer.singleShot(0, group, lambda: _relayout_group(group))


def _all(*builds: Callable[[Page], None]) -> Callable[[Page], None]:
    """One tab's settings made by several builders, one after the other."""
    def build(page: Page) -> None:
        for make in builds:
            make(page)
    return build


def _add_expanding(group: SettingCardGroup, card: ExpandSettingCard) -> None:
    """Add a card that opens and closes to ``group``. Once it's done moving,
    the group is measured again: a height it was held at while the card was
    open would otherwise leave a gap when it closes."""
    group.addSettingCard(card)
    card.expandAni.finished.connect(lambda: _relayout_group(group))


class FoldCard(ExpandSettingCard):
    """An :class:`ExpandSettingCard` that measures what's inside at its real
    width. The stock card asks for the inside's preferred height, which is
    wrong for text that wraps, so a closed card stayed taller than its
    header (a gap under it) and the cards below jumped at the end."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.expandAni.finished.connect(self._settle)
        self.fill: Callable[[], None] | None = None  # makes what's inside, when first opened

    def fill_now(self) -> None:
        if self.fill is not None:
            fill, self.fill = self.fill, None
            fill()

    def setExpand(self, isExpand: bool) -> None:
        if isExpand:
            self.fill_now()
        super().setExpand(isExpand)

    def _view_height(self) -> int:
        layout = self.viewLayout
        width = self.view.width() or self.width()
        if layout.hasHeightForWidth() and width > 0:
            return layout.totalHeightForWidth(width)
        return layout.sizeHint().height()

    def _onExpandValueChanged(self):
        h = self.viewportMargins().top()
        self.setFixedHeight(max(h + self._view_height() - self.verticalScrollBar().value(), h))

    def _adjustViewSize(self):
        h = self._view_height()
        self.spaceWidget.setFixedHeight(h)
        if self.isExpand:
            self.setFixedHeight(self.card.height() + h)

    def _settle(self) -> None:
        """Once it's done moving: exactly its header, or header and inside."""
        top = self.viewportMargins().top()
        self.setFixedHeight(top + self._view_height() if self.isExpand else top)


class MoreCard(FoldCard):
    """A group's less-used settings, folded under one row: their defaults
    suit most players, so the page reads shorter. Cards go in with
    ``addSettingCard``, as into a group."""

    def __init__(self, title: str, content: str):
        super().__init__(FIF.MORE, title, content)
        self.viewLayout.setContentsMargins(24, 2, 0, 6)
        self.viewLayout.setSpacing(2)
        # A card inside may grow taller once it has the open view's width.
        self.expandAni.finished.connect(self._adjustViewSize)

    def addSettingCard(self, card: QWidget) -> None:
        self.viewLayout.addWidget(card)
        self._adjustViewSize()


def _folded_in(card: QWidget) -> MoreCard | None:
    """The closed :class:`MoreCard` hiding ``card``, if any."""
    parent = card.parentWidget()
    while parent is not None and not isinstance(parent, MoreCard):
        parent = parent.parentWidget()
    return parent if parent is not None and not parent.isExpand else None


def _fold_of(card: QWidget) -> MoreCard | None:
    """The :class:`MoreCard` ``card`` is folded under (open or closed), if any."""
    parent = card.parentWidget()
    while parent is not None and not isinstance(parent, MoreCard):
        parent = parent.parentWidget()
    return parent


def _hide_locked_folds(folds: dict[MoreCard | None, list[bool]]) -> None:
    """A fold whose settings are all locked (``folds``: fold -> each of its
    settings locked?) is hidden: there's nothing in it to set yet."""
    for fold, offs in folds.items():
        if fold is None:
            continue
        hide = all(offs) and len(offs) >= fold.viewLayout.count()
        if fold.isVisibleTo(fold.parentWidget()) == hide:
            if hide and fold.isExpand:
                fold.setExpand(False)
            fold.setVisible(not hide)
            group = fold.parentWidget()
            while group is not None and not isinstance(group, SettingCardGroup):
                group = group.parentWidget()
            if group is not None:
                _relayout_soon(group)


HELP_WIDTH = 560  # px: a card's explanation wraps here rather than running across a wide window


class Card(SettingCard):
    """A setting card whose description doubles as its error line."""

    def __init__(self, icon, title: str, help_text: str, control: QWidget | None = None, *extra: QWidget):
        super().__init__(icon, title, help_text or " ")
        self.help_text = help_text
        self.contentLabel.setMaximumWidth(HELP_WIDTH)
        self.controls = ([control] if control else []) + list(extra)
        for w in self.controls:
            self.hBoxLayout.addWidget(w, 0, Qt.AlignRight | Qt.AlignVCenter)
            self.hBoxLayout.addSpacing(8)
        self.hBoxLayout.addSpacing(8)
        # The title and explanation wrap instead of widening the window, and
        # the card grows to fit them (SettingCard is a fixed 70 px otherwise).
        # Their column takes the spare width (the base class gives it to a
        # stretch after it, and pins the labels to their one-line width).
        for label in (self.titleLabel, self.contentLabel):
            label.setWordWrap(True)
            self.vBoxLayout.setAlignment(label, Qt.Alignment())
        # Centre the text with stretches: the layouts' own centring goes by a
        # wrapping label's preferred size, which Qt makes narrow and tall.
        self.hBoxLayout.setAlignment(Qt.Alignment())
        self.vBoxLayout.setAlignment(Qt.Alignment())
        self.vBoxLayout.insertStretch(0, 1)
        self.vBoxLayout.addStretch(1)
        self.hBoxLayout.setStretch(2, 1)  # the title/explanation column
        self.hBoxLayout.setStretch(4, 0)  # the base class's stretch
        # Measure once the labels have their new width (the card's own resize
        # comes before its layout moves them).
        self.titleLabel.installEventFilter(self)
        for w in self.controls:
            if isinstance(w, QLabel) and w.wordWrap():
                w.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.Resize:
            self._fit_soon()
        return super().eventFilter(obj, event)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if event.size().width() != event.oldSize().width() and self.titleLabel.width() > 0:
            # Its layout has already given the labels their new width: fit
            # now, so the group places the cards below by the new height in
            # this same pass (later, every card would jump a frame after).
            self._fit_height()
        else:
            self._fit_soon()

    def setContent(self, content: str) -> None:
        super().setContent(content)
        self._fit_soon()

    def _fit_soon(self) -> None:
        # Not in the middle of a layout pass: a height set there isn't laid out.
        if not getattr(self, "_fit_due", False):
            self._fit_due = True
            QTimer.singleShot(0, self, self._fit_height)

    def _fit_height(self) -> None:
        self._fit_due = False
        width = self.titleLabel.width()
        if width <= 0:
            return
        text = (self.contentLabel.heightForWidth(min(width, HELP_WIDTH)) if self.contentLabel.text().strip()
                else 0)
        needed = max(CARD_HEIGHT, self.titleLabel.heightForWidth(width) + text + 26)
        for w in self.controls:  # a wrapping label used as the control (e.g. what was found)
            if isinstance(w, QLabel) and w.wordWrap() and w.width() > 0:
                needed = max(needed, w.heightForWidth(w.width()) + 24)
            needed = max(needed, w.minimumHeight() + 24)  # a control that may not be squeezed (Deploy from)
        if needed != self.height():
            self.setFixedHeight(needed)
            self.hBoxLayout.setGeometry(self.rect())
            # The group's layout only follows a card's height when its width
            # didn't change too: have it place its cards and measure again.
            group = self.parentWidget()
            if isinstance(group, SettingCardGroup) and not getattr(group, "_relayout_due", False):
                group._relayout_due = True
                _relayout_soon(group)

    def show_error(self, message: str | None) -> None:
        if message:
            self.setContent(f"⚠  {message}")
            tint(self.contentLabel, BAD)
        else:
            self.setContent(self.help_text or " ")
            tint(self.contentLabel, None)

    def show_warning(self, message: str) -> None:
        self.setContent(f"⚠  {message}")
        tint(self.contentLabel, WARN)


def to_pixmap(image: np.ndarray) -> QPixmap:
    """A BGR OpenCV image as a QPixmap."""
    rgb = np.ascontiguousarray(image[:, :, ::-1])
    h, w = rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data, w, h, 3 * w, QImage.Format_RGB888).copy())


class CropCanvas(QWidget):
    """Shows a screenshot scaled to fit; drag to select a box on it."""

    def __init__(self):
        super().__init__()
        self.image: np.ndarray | None = None
        self._pixmap: QPixmap | None = None
        self._start: QPoint | None = None
        self._box: QRect | None = None  # in image pixels
        self.on_change: Callable[[], None] = lambda: None
        self.setMinimumHeight(360)
        self.setCursor(Qt.CrossCursor)

    def set_image(self, image: np.ndarray) -> None:
        self.image, self._pixmap, self._box = image, to_pixmap(image), None
        self.on_change()
        self.update()

    def selection(self) -> Rect | None:
        if self._box is None or self._box.width() < 4 or self._box.height() < 4:
            return None
        b = self._box
        return Rect(b.x(), b.y(), b.width(), b.height())

    def crop(self) -> np.ndarray | None:
        r = self.selection()
        if self.image is None or r is None:
            return None
        return self.image[r.y:r.y + r.h, r.x:r.x + r.w].copy()

    def select(self, rect: Rect | None) -> None:
        self._box = QRect(rect.x, rect.y, rect.w, rect.h) if rect else None
        self.on_change()
        self.update()

    def _frame(self) -> tuple[QRect, float]:
        """Where the image is drawn, and widget pixels per image pixel."""
        iw, ih = self._pixmap.width(), self._pixmap.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = round(iw * scale), round(ih * scale)
        return QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h), scale

    def _to_image(self, pos: QPoint) -> QPoint:
        frame, scale = self._frame()
        x = min(max(round((pos.x() - frame.x()) / scale), 0), self._pixmap.width())
        y = min(max(round((pos.y() - frame.y()) / scale), 0), self._pixmap.height())
        return QPoint(x, y)

    def mousePressEvent(self, event) -> None:
        if self._pixmap is not None and event.button() == Qt.LeftButton:
            self._start = self._to_image(event.position().toPoint())
            self._box = QRect(self._start, self._start)
            self.update()

    def mouseMoveEvent(self, event) -> None:
        if self._start is not None:
            self._box = QRect(self._start, self._to_image(event.position().toPoint())).normalized()
            self.update()

    def mouseReleaseEvent(self, event) -> None:
        if self._start is not None:
            self._start = None
            self.on_change()

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255, 10))
        if self._pixmap is None:
            painter.setPen(QColor(str(MUTED)))
            painter.drawText(self.rect(), Qt.AlignCenter, "Take a screenshot or open one, then drag a box around the button.")
            return
        frame, scale = self._frame()
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawPixmap(frame, self._pixmap)
        if self._box is not None:
            b = self._box
            shown = QRect(frame.x() + round(b.x() * scale), frame.y() + round(b.y() * scale),
                          round(b.width() * scale), round(b.height() * scale))
            painter.fillRect(shown, QColor(76, 154, 255, 50))
            painter.setPen(QPen(QColor(str(ACCENT)), 2))
            painter.drawRect(shown)


class RedactEditor(QWidget):
    """A screenshot to share, with a box over each thing blocked out (the
    ones COCFARM put there and the user's own): drag on the picture to add
    one, drag a box to move it, its edges or corners to resize it; a
    right-click, or Delete on the picked one, takes it off."""

    HANDLE = 6  # widget px either side of an edge or corner that grab it
    SMALLEST = 6  # image px: a box drawn smaller isn't kept
    _CURSORS = {"move": Qt.SizeAllCursor, "tl": Qt.SizeFDiagCursor, "br": Qt.SizeFDiagCursor,
                "tr": Qt.SizeBDiagCursor, "bl": Qt.SizeBDiagCursor, "l": Qt.SizeHorCursor, "r": Qt.SizeHorCursor,
                "t": Qt.SizeVerCursor, "b": Qt.SizeVerCursor}

    def __init__(self, empty: str = "No error screenshot picked."):
        super().__init__()
        self.image: np.ndarray | None = None  # the screenshot as saved
        self.areas: list[tuple[str, Rect]] = []  # (what it covers, where), drawn in this order
        self.selected: int | None = None
        self.on_change: Callable[[], None] = lambda: None
        self._empty = empty
        self._view: np.ndarray | None = None  # the screenshot with the boxes blocked out
        self._pixmap: QPixmap | None = None
        self._drag: tuple[str, QPoint, Rect, bool] | None = None  # (edge or "move", start, box before, a new box)
        self._history: list[tuple[list[tuple[str, Rect]], int | None]] = []
        self.setMinimumHeight(300)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

    # ---- what's shown
    def set_image(self, image: np.ndarray, areas: list[tuple[str, Rect]]) -> None:
        self.image, self.areas, self.selected, self._history = image, list(areas), None, []
        self._render()

    def clear(self) -> None:
        self.image, self.areas, self.selected, self._history = None, [], None, []
        self._view, self._pixmap = None, None
        self.update()

    def view(self) -> np.ndarray | None:
        """The picture as it will be shared."""
        return self._view

    def _render(self) -> None:
        from farmbot import redact

        if self.image is not None:
            self._view = redact.cover(self.image.copy(), self.areas)
            self._pixmap = to_pixmap(self._view)
        self.update()

    def _changed(self) -> None:
        self._render()
        self.on_change()

    # ---- changes (each can be undone)
    def _remember(self) -> None:
        self._history.append((list(self.areas), self.selected))
        del self._history[:-100]

    def can_undo(self) -> bool:
        return bool(self._history)

    def undo(self) -> None:
        if self._history:
            self.areas, self.selected = self._history.pop()
            self._changed()

    def add(self, what: str, rect: Rect) -> None:
        self._remember()
        self.areas.append((what, rect))
        self.selected = len(self.areas) - 1
        self._changed()

    def remove_selected(self) -> None:
        if self.selected is not None:
            self._remember()
            del self.areas[self.selected]
            self.selected = None
            self._changed()

    def reset(self, areas: list[tuple[str, Rect]]) -> None:
        self._remember()
        self.areas, self.selected = list(areas), None
        self._changed()

    # ---- where things are
    def _frame(self) -> tuple[QRect, float]:
        iw, ih = self._pixmap.width(), self._pixmap.height()
        scale = min(self.width() / iw, self.height() / ih)
        w, h = round(iw * scale), round(ih * scale)
        return QRect((self.width() - w) // 2, (self.height() - h) // 2, w, h), scale

    def _to_image(self, pos: QPoint) -> QPoint:
        frame, scale = self._frame()
        x = min(max(round((pos.x() - frame.x()) / scale), 0), self._pixmap.width())
        y = min(max(round((pos.y() - frame.y()) / scale), 0), self._pixmap.height())
        return QPoint(x, y)

    def shown(self, r: Rect) -> QRect:
        """Where box ``r`` (in image pixels) is drawn on the widget."""
        frame, scale = self._frame()
        return QRect(frame.x() + round(r.x * scale), frame.y() + round(r.y * scale),
                     max(round(r.w * scale), 1), max(round(r.h * scale), 1))

    def hit(self, pos: QPoint) -> tuple[int | None, str | None]:
        """The box at ``pos`` and what of it: an edge or corner ("t", "br"…)
        or "move" (inside). The picked box first, then the top one."""
        if self._pixmap is None:
            return None, None
        order = list(range(len(self.areas) - 1, -1, -1))
        if self.selected is not None:
            order.remove(self.selected)
            order.insert(0, self.selected)
        h = self.HANDLE
        for i in order:
            r = self.shown(self.areas[i][1])
            if not r.adjusted(-h, -h, h, h).contains(pos):
                continue
            x, y = pos.x(), pos.y()
            edge = (("t" if abs(y - r.top()) <= h else "b" if abs(y - r.bottom()) <= h else "")
                    + ("l" if abs(x - r.left()) <= h else "r" if abs(x - r.right()) <= h else ""))
            if edge or r.contains(pos):
                return i, edge or "move"
        return None, None

    # ---- the mouse and keys
    def mousePressEvent(self, event) -> None:
        if self._pixmap is None:
            return
        self.setFocus()
        pos = event.position().toPoint()
        i, part = self.hit(pos)
        if event.button() == Qt.RightButton:
            if i is not None:
                self.selected = i
                self.remove_selected()
            return
        if event.button() != Qt.LeftButton:
            return
        start = self._to_image(pos)
        self._remember()
        if i is None:  # a new box, from here
            self.areas.append(("by hand", Rect(start.x(), start.y(), 0, 0)))
            self.selected, part = len(self.areas) - 1, "br"
        else:
            self.selected = i
        self._drag = (part, start, self.areas[self.selected][1], i is None)
        self._changed()

    def mouseMoveEvent(self, event) -> None:
        pos = event.position().toPoint()
        if self._drag is None:
            _, part = self.hit(pos)
            self.setCursor(self._CURSORS.get(part, Qt.CrossCursor))
            return
        part, start, b, _new = self._drag
        at = self._to_image(pos)
        dx, dy = at.x() - start.x(), at.y() - start.y()
        width, height = self._pixmap.width(), self._pixmap.height()
        if part == "move":
            x = min(max(b.x + dx, 0), max(width - b.w, 0))
            y = min(max(b.y + dy, 0), max(height - b.h, 0))
            r = Rect(x, y, b.w, b.h)
        else:
            x0, y0, x1, y1 = b.x, b.y, b.x + b.w, b.y + b.h
            if "l" in part:
                x0 += dx
            if "r" in part:
                x1 += dx
            if "t" in part:
                y0 += dy
            if "b" in part:
                y1 += dy
            x0, x1 = sorted((min(max(x0, 0), width), min(max(x1, 0), width)))
            y0, y1 = sorted((min(max(y0, 0), height), min(max(y1, 0), height)))
            r = Rect(x0, y0, x1 - x0, y1 - y0)
        what, _ = self.areas[self.selected]
        self.areas[self.selected] = (what, r)
        self._render()

    def mouseReleaseEvent(self, event) -> None:
        if self._drag is None:
            return
        _part, _start, before, new = self._drag
        self._drag = None
        r = self.areas[self.selected][1]
        if new and (r.w < self.SMALLEST or r.h < self.SMALLEST):  # a click, not a box: just picks nothing
            self.areas.pop()
            self.selected = None
            self._history.pop()
        elif r == before:  # a click on a box: picked, nothing changed
            self._history.pop()
        self._changed()

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key_Delete, Qt.Key_Backspace):
            self.remove_selected()
        elif event.key() == Qt.Key_Z and event.modifiers() & Qt.ControlModifier:
            self.undo()
        elif event.key() == Qt.Key_Escape and self.selected is not None:
            self.selected = None
            self._changed()
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        from farmbot import redact

        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(255, 255, 255, 10))
        if self._pixmap is None:
            painter.setPen(QColor(str(MUTED)))
            painter.drawText(self.rect(), Qt.AlignCenter, self._empty)
            return
        frame, _ = self._frame()
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        painter.drawPixmap(frame, self._pixmap)
        accent = QColor(str(ACCENT))
        font = painter.font()
        font.setPixelSize(11)
        font.setBold(True)
        painter.setFont(font)
        for i, (what, r) in enumerate(self.areas):
            box = self.shown(r)
            picked = i == self.selected
            pen = QPen(accent if picked or what == "by hand" else QColor(255, 255, 255, 200), 2 if picked else 1)
            if what != "by hand" and not picked:
                pen.setStyle(Qt.DashLine)  # COCFARM's own boxes: dashed
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            painter.drawRect(box)
            label = redact.LABELS.get(what, what)
            tag_w = painter.fontMetrics().horizontalAdvance(label) + 10
            if box.width() > tag_w and box.height() > 18:
                tag = QRect(box.x() + 1, box.y() + 1, tag_w, 16)
                painter.fillRect(tag, accent if picked or what == "by hand" else QColor(0, 0, 0, 150))
                painter.setPen(QColor(255, 255, 255))
                painter.drawText(tag, Qt.AlignCenter, label)
            if picked:
                painter.setPen(QPen(accent, 1))
                painter.setBrush(QColor(255, 255, 255))
                for hx in (box.left(), box.center().x(), box.right()):
                    for hy in (box.top(), box.center().y(), box.bottom()):
                        if (hx, hy) != (box.center().x(), box.center().y()):
                            painter.drawRect(QRect(hx - 4, hy - 4, 8, 8))
                painter.setBrush(Qt.NoBrush)


def _muted(label: QLabel) -> QLabel:
    tint(label, MUTED)
    return label


STAR_ON, STAR_OFF = "\u2605", "\u2606"  # the starred profile: new accounts start from its settings
STAR = Tone("#f5c542", "#8a6100")
AVATARS = ("#2f6fdf", "#0f8a5f", "#b5530f", "#8b3fbf", "#c42b6a", "#00838f", "#5b5fc7")  # white text reads on each


GOOD_FILL, BAD_FILL = "rgba(16,124,16,0.16)", "rgba(196,43,28,0.16)"  # behind a green or a red pill


def here_colours(here: bool) -> tuple[Tone, str]:
    """A pill's colours on the Farms page: green for the farm (or the account
    of the farm) this window shows, red for the others."""
    return (GOOD, GOOD_FILL) if here else (BAD, BAD_FILL)


OPEN_FILL = "rgba(76,154,255,0.18)"  # behind an "Emulator open" pill


def open_pill(tip: str) -> QLabel:
    """"Emulator open": this farm's (or account's) emulator instance is open on this PC."""
    label = pill("Emulator open", ACCENT, OPEN_FILL)
    label.setObjectName("emulator_open")
    label.setToolTip(tip)
    return label


def pill(text: str, tone: Tone, background: str) -> QLabel:
    """A small rounded label: what an account is (in use, the default)."""
    label = QLabel(text)
    tint(label, tone, f"background: {background}; border-radius: 9px; padding: 1px 8px; font-size: 12px; "
                      "font-weight: 600;")
    return label


# The resources' colours, for the tags saying what an upgrade may spend.
RESOURCE_TAGS = {"gold": ("Gold", Tone("#f5c542", "#8a6100"), "rgba(245,197,66,0.18)"),
                 "elixir": ("Elixir", Tone("#d68cff", "#8b3fbf"), "rgba(184,90,230,0.18)"),
                 "dark": ("Dark elixir", Tone("#b9b2d6", "#3d3654"), "rgba(90,80,130,0.22)"),
                 "ore": ("Ore", Tone("#7fd3ff", "#1f6a94"), "rgba(80,170,230,0.18)")}


WATCH_MARGIN = 12  # px left above the panel scrolled to the top on Start
WATCH_HOLD_MS = 40  # drawing paused while the page settles after the status panel changes size
LOG_MIN = 80  # the step-by-step log's least height (on Start it grows to fill the window)
LOG_LINES = 5000  # lines the window's log keeps (the oldest go; the log files keep them all)


class _Watcher(QObject):
    """Calls ``callback`` when a watched widget gets one of ``kinds`` of event."""

    def __init__(self, parent: QObject, kinds: tuple, callback) -> None:
        super().__init__(parent)
        self.kinds, self.callback = kinds, callback

    def eventFilter(self, obj, event) -> bool:
        if event.type() in self.kinds:
            self.callback()
        return False


SETTING_HREF = "setting:"  # a link in the log to a setting: "setting:attack.no_loot_seconds"


def linked_log_line(line: str, links=()) -> str:
    """``line`` as HTML, each setting's title in it (``links``: (title,
    config path) each, see :func:`diag.links`) a link to that setting, the
    first time it's written."""
    spans = []
    for title, path in links:
        at = line.find(title)
        if at >= 0 and not any(at < end and start < at + len(title) for start, end, _ in spans):
            spans.append((at, at + len(title), path))
    out, done = [], 0
    for start, end, path in sorted(spans):
        out.append(escape(line[done:start]))
        out.append(f'<a href="{SETTING_HREF}{escape(path)}" style="color:{ACCENT}; text-decoration: underline;">'
                   f'{escape(line[start:end])}</a>')
        done = end
    out.append(escape(line[done:]))
    return "".join(out)


class _LogLinks(QObject):
    """The log's setting links: a pointing hand over one, and a click (not
    the end of a text selection) opens its setting with ``go``."""

    def __init__(self, view: QPlainTextEdit, go: Callable[[str], None]) -> None:
        super().__init__(view)
        self.view, self.go = view, go
        view.viewport().setMouseTracking(True)
        view.viewport().installEventFilter(self)

    def _href(self, event) -> str:
        href = self.view.anchorAt(event.position().toPoint())
        return href[len(SETTING_HREF):] if href.startswith(SETTING_HREF) else ""

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind == QEvent.MouseMove:
            obj.setCursor(Qt.PointingHandCursor if self._href(event) else Qt.IBeamCursor)
        elif kind == QEvent.MouseButtonRelease and event.button() == Qt.LeftButton:
            path = self._href(event)
            if path and not self.view.textCursor().hasSelection():
                self.go(path)
                return True
        return False


def _point_at(card: QWidget, seconds: float = 2.5) -> None:
    """An accent outline round ``card`` for a moment: the setting a log link opened."""
    ring = QFrame(card)
    ring.setAttribute(Qt.WA_TransparentForMouseEvents)
    ring.setStyleSheet(f"QFrame {{ border: 2px solid {ACCENT}; border-radius: 6px; background: transparent; }}")
    ring.setGeometry(card.rect())
    ring.show()
    ring.raise_()
    QTimer.singleShot(int(seconds * 1000), ring, ring.deleteLater)


class FitCard(SimpleCardWidget):
    """A card as tall as what's in it at its width (wrapped text included):
    the settings groups lay their cards out by the cards' own height."""

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._fit_soon()

    def event(self, event) -> bool:
        handled = super().event(event)
        # What's in it changed size (rows restyled, text set) at the same
        # width: fit again, or the last of it spills out of the card.
        if event.type() == QEvent.LayoutRequest:
            self._fit_soon()
        return handled

    def _fit_soon(self) -> None:
        # Not in the middle of a layout pass: a height set there isn't laid out.
        if not getattr(self, "_fit_due", False):
            self._fit_due = True
            QTimer.singleShot(0, self, self._fit)

    def _fit(self) -> None:
        self._fit_due = False
        layout = self.layout()
        height = layout.heightForWidth(self.width()) if layout is not None and layout.hasHeightForWidth() else -1
        if height <= 0 and layout is not None:
            height = layout.sizeHint().height()
        if height > 0 and height != self.height():
            self.setFixedHeight(height)
            # The group's layout only follows a card's height when its width
            # didn't change too (as on :class:`Card`): have it place its cards again.
            group = self.parentWidget()
            if isinstance(group, SettingCardGroup) and not getattr(group, "_relayout_due", False):
                group._relayout_due = True
                _relayout_soon(group)


class ListCard(FitCard):
    """A card with a title and an explanation over a list; the explanation
    doubles as its error line, as on :class:`Card`."""

    def __init__(self, title: str, help_text: str):
        super().__init__()
        self.help_text = help_text
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(16, 12, 16, 14)
        self.column.setSpacing(8)
        self.column.addWidget(StrongBodyLabel(title))
        self.hint = _muted(_wrapping(CaptionLabel(help_text)))
        self.column.addWidget(self.hint)

    def show_error(self, message: str | None) -> None:
        self.hint.setText(f"⚠  {message}" if message else self.help_text)
        tint(self.hint, BAD if message else MUTED)

    def show_warning(self, message: str) -> None:
        self.hint.setText(f"⚠  {message}")
        tint(self.hint, WARN)


class PriorityList(QWidget):
    """Rows to put in order with up and down buttons, each with a switch:
    what gets upgraded first. ``rows``: key -> (icon, title, resources)."""

    def __init__(self, rows: dict[str, tuple[Any, str, tuple[str, ...]]], parent: QWidget | None = None):
        super().__init__(parent)
        self.layout_ = QVBoxLayout(self)
        self.layout_.setContentsMargins(0, 0, 0, 0)
        self.layout_.setSpacing(6)
        self.order = list(rows)
        self.rows: dict[str, QWidget] = {}
        self.ranks: dict[str, QLabel] = {}
        self.switches: dict[str, SwitchButton] = {}
        self.tags: dict[str, dict[str, QLabel]] = {}  # key -> resource -> its tag
        self.buttons: list[QWidget] = []
        self.arrows: dict[str, tuple[QWidget, QWidget]] = {}  # key -> its Earlier and Later buttons
        self.callbacks: list[Callable] = []
        for key, (icon, title, resources) in rows.items():
            row = SimpleCardWidget()
            line = QHBoxLayout(row)
            line.setContentsMargins(12, 8, 12, 8)
            line.setSpacing(10)
            rank = SubtitleLabel("")
            rank.setFixedWidth(24)
            rank.setAlignment(Qt.AlignCenter)
            tint(rank, ACCENT)
            picture = IconWidget(icon)
            picture.setFixedSize(20, 20)
            name = StrongBodyLabel(title)
            name.setMinimumWidth(110)
            line.addWidget(rank)
            line.addWidget(picture)
            line.addWidget(name)
            self.tags[key] = {}
            for resource in resources:
                text, tone, background = RESOURCE_TAGS[resource]
                tag = self.tags[key][resource] = pill(text, tone, background)
                line.addWidget(tag)
            line.addStretch(1)
            up, down = TransparentToolButton(FIF.UP), TransparentToolButton(FIF.DOWN)
            up.setToolTip("Earlier")
            down.setToolTip("Later")
            up.clicked.connect(lambda _=False, k=key: self.move(k, -1))
            down.clicked.connect(lambda _=False, k=key: self.move(k, 1))
            switch = SwitchButton()
            # The first row has no Earlier and the last no Later: the one arrow left sits in the
            # middle of where the two go, so every row's arrows line up.
            arrows = QWidget()
            pair = QHBoxLayout(arrows)
            pair.setContentsMargins(0, 0, 0, 0)
            pair.setSpacing(line.spacing())
            pair.setAlignment(Qt.AlignCenter)
            pair.addWidget(up)
            pair.addWidget(down)
            arrows.setFixedWidth(up.sizeHint().width() + down.sizeHint().width() + line.spacing())
            self.arrows[key] = (up, down)
            line.addWidget(arrows)
            line.addSpacing(6)
            line.addWidget(switch)
            self.rows[key], self.ranks[key], self.switches[key] = row, rank, switch
            self.buttons += [up, down]
            row.installEventFilter(self)  # a row switched off (locked) fades whole: not just its switch
        self.set_order(self.order)

    def eventFilter(self, obj, event) -> bool:
        if event.type() == QEvent.EnabledChange and obj in self.rows.values():
            _fade(obj, not obj.isEnabled())
        return False

    def lock(self, key: str, off: bool, why: str = "") -> None:
        """Row ``key`` greyed out (``off``), saying ``why`` when pointed at."""
        self.rows[key].setEnabled(not off)
        self.rows[key].setToolTip(why if off else "")

    def lock_resource(self, resource: str, off: bool, why: str = "") -> None:
        """Every row's ``resource`` tag faded (``off``): it isn't spent yet."""
        for tags in self.tags.values():
            if resource in tags:
                _fade(tags[resource], off)
                tags[resource].setToolTip(why if off else "")

    def move(self, key: str, step: int) -> None:
        i = self.order.index(key)
        j = min(max(i + step, 0), len(self.order) - 1)
        if i == j:
            return
        order = list(self.order)
        order[i], order[j] = order[j], order[i]
        self.set_order(order)
        for cb in self.callbacks:
            cb()

    def set_order(self, order: list[str]) -> None:
        known = [k for k in dict.fromkeys(order) if k in self.rows]
        self.order = known + [k for k in self.rows if k not in known]
        for row in self.rows.values():
            self.layout_.removeWidget(row)
        for n, key in enumerate(self.order, 1):
            self.layout_.addWidget(self.rows[key])
            self.ranks[key].setText(str(n))
            up, down = self.arrows[key]
            up.setVisible(n > 1)  # (nothing is earlier than the first, or later than the last)
            down.setVisible(n < len(self.order))

    def binding(self) -> Binding:
        return Binding(lambda: list(self.order), self.set_order, self.callbacks.append, self.buttons)


def avatar(name: str, size: int = 40) -> QLabel:
    """A coloured circle with the name's first letter; the same name always
    gets the same colour."""
    label = QLabel(name[:1].upper() or "?")
    label.setFixedSize(size, size)
    label.setAlignment(Qt.AlignCenter)
    colour = AVATARS[sum(map(ord, name)) % len(AVATARS)]
    label.setStyleSheet(f"background: {colour}; color: white; border-radius: {size // 2}px; "
                        f"font-size: {size * 2 // 5}px; font-weight: 600;")
    return label


EMULATOR_LOOK = {"ldplayer": ("LD", "#d9822b"), "mumu": ("MU", "#1f9d55"), "bluestacks": ("BS", "#2f6fdf")}
_EMULATOR_PICTURES: dict[tuple[str, str, int, float], QPixmap] = {}


def emulator_picture(mode: str, install: str = "", size: int = 40) -> QLabel:
    """An emulator instance's picture: the emulator's own icon (from its
    program on this PC; else its initials on its colour), with its version
    number on it (LDPlayer 9, LDPlayer 14, BlueStacks 5...)."""
    ratio = QApplication.instance().devicePixelRatio() if QApplication.instance() else 1.0
    key = (mode, install, size, ratio)
    pixmap = _EMULATOR_PICTURES.get(key)
    if pixmap is None:
        program, version = instances.emulator_badge(mode, install)
        pixmap = QPixmap(round(size * ratio), round(size * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        painter.setRenderHint(QPainter.SmoothPixmapTransform)
        inner = size - 4
        icon = QFileIconProvider().icon(QFileInfo(str(program))) if program is not None else QIcon()
        if not icon.isNull():
            painter.drawPixmap(QRect(0, 0, inner, inner), icon.pixmap(QSize(inner, inner) * 2))
        else:
            letters, colour = EMULATOR_LOOK.get(mode, ("?", AVATARS[0]))
            painter.setPen(Qt.NoPen)
            painter.setBrush(QColor(colour))
            painter.drawRoundedRect(QRect(0, 0, inner, inner), 8, 8)
            font = painter.font()
            font.setPixelSize(inner * 2 // 5)
            font.setBold(True)
            painter.setFont(font)
            painter.setPen(QColor("white"))
            painter.drawText(QRect(0, 0, inner, inner), Qt.AlignCenter, letters)
        if version:
            font = painter.font()
            font.setPixelSize(max(9, size // 4))
            font.setBold(True)
            painter.setFont(font)
            width = painter.fontMetrics().horizontalAdvance(version) + 8
            height = max(14, size * 2 // 5)
            tag = QRect(size - width, size - height, width, height)
            painter.setPen(QPen(QColor("white"), 1.5))
            painter.setBrush(QColor("#202020"))
            painter.drawRoundedRect(tag.adjusted(1, 1, -1, -1), height / 2 - 1, height / 2 - 1)
            painter.setPen(QColor("white"))
            painter.drawText(tag, Qt.AlignCenter, version)
        painter.end()
        _EMULATOR_PICTURES[key] = pixmap
    label = QLabel()
    label.setFixedSize(size, size)
    label.setPixmap(pixmap)
    name = install or instances.EMULATOR_NAMES.get(mode, mode)
    version = instances.emulator_badge(mode, install)[1]
    label.setToolTip(name if mode == "ldplayer" or not version else f"{name} {version}")
    return label


class BelowTitleBar:
    """For a dimmed dialog over the window: the dimming starts below the
    title bar, so the window can still be dragged, and its minimise,
    maximise and close buttons light up and work in one click. (Mix in
    before the dialog class.)"""

    def _fit_below_title_bar(self) -> None:
        parent, main = self.parentWidget(), self.window()
        bar = getattr(main, "titleBar", None)
        if parent is None or bar is None:
            return
        top = max(0, bar.mapTo(main, QPoint(0, bar.height())).y() - parent.mapTo(main, QPoint(0, 0)).y())
        self.setGeometry(0, top, parent.width(), parent.height() - top)

    def showEvent(self, e) -> None:
        self._fit_below_title_bar()
        super().showEvent(e)

    def eventFilter(self, obj, e: QEvent) -> bool:
        if obj is self.window() and e.type() == QEvent.Resize:  # the base class would cover the title bar again
            self._fit_below_title_bar()
            return False
        return super().eventFilter(obj, e)


class Confirm(BelowTitleBar, MessageBox):
    """An "are you sure?" box."""


class ShareDialog(BelowTitleBar, MessageBoxBase):
    """Before an error screenshot is copied or saved: the picture just as it
    will go, to look over, with the same editor to block anything else."""

    def __init__(self, image: np.ndarray, areas: list[tuple[str, Rect]], found: list[tuple[str, Rect]],
                 action: str, parent: QWidget):
        super().__init__(parent)
        self.found = found
        self.viewLayout.setSpacing(8)
        self.viewLayout.addWidget(SubtitleLabel("Check it before you share it"))
        self.viewLayout.addWidget(_wrapping(tint(BodyLabel(
            "This is the picture that goes. Drag on it to block more; drag a box to move or resize it; "
            "right-click a box to take it off."), MUTED)))
        self.status = _wrapping(CaptionLabel(""))
        self.viewLayout.addWidget(self.status)
        self.editor = RedactEditor()
        # As big as the window leaves room for, with the words and buttons around it (the smallest window too).
        high = max(200, min(594, parent.window().height() - 400))
        self.editor.setMinimumSize(round(high * image.shape[1] / image.shape[0]), high)
        self.editor.set_image(image, areas)
        self.editor.on_change = self._changed
        self.viewLayout.addWidget(self.editor, 1)
        self.remove_button = PushButton(FIF.DELETE, "Remove box")
        self.remove_button.clicked.connect(self.editor.remove_selected)
        self.undo_button = PushButton(FIF.RETURN, "Undo")
        self.undo_button.clicked.connect(self.editor.undo)
        for i, w in enumerate((self.remove_button, self.undo_button)):  # beside Copy and Back: no row of their own
            self.buttonLayout.insertWidget(i, w)
        self.yesButton.setText(action)
        self.cancelButton.setText("Back")
        self.setClosableOnMaskClicked(True)  # a click beside it goes back too
        self.widget.setMinimumWidth(min(820, max(560, self.editor.minimumWidth() + 60)))
        self._changed()

    def _changed(self) -> None:
        from farmbot import redact

        text, warn = redact.describe(self.editor.areas, self.found)
        self.status.setText(text)
        tint(self.status, WARN if warn else MUTED)
        self.remove_button.setEnabled(self.editor.selected is not None)
        self.undo_button.setEnabled(self.editor.can_undo())


class NameDialog(BelowTitleBar, MessageBoxBase):
    """Ask for a profile's new name."""

    def __init__(self, title: str, name: str, parent: QWidget):
        super().__init__(parent)
        self.viewLayout.addWidget(SubtitleLabel(title))
        self.edit = LineEdit()
        self.edit.setText(name)
        self.edit.selectAll()
        self.viewLayout.addWidget(self.edit)
        self.yesButton.setText("Rename")
        self.widget.setMinimumWidth(360)


class VillageDialog(BelowTitleBar, MessageBoxBase):
    """The account's village data, as the game's Data Export gave it: its
    Town Hall, buildings and army, and what isn't unlocked yet."""

    def __init__(self, path, parent: QWidget):
        super().__init__(parent)
        self.viewLayout.addWidget(SubtitleLabel("Village data"))
        kept = townhall.load_export(path)
        if kept is None:
            self.viewLayout.addWidget(_wrapping(BodyLabel(
                "Not read yet. With \"Read the village data once a day\" on, the bot reads it in the game "
                "(Settings → More Settings → Data Export) the next time it's in the home village.")))
        else:
            export, read_on = kept
            village = townhall.parse(json.dumps(export))
            when = f" · read {read_on}" if read_on else ""
            self.viewLayout.addWidget(tint(CaptionLabel(f"Town Hall {village.town_hall}{when} · from the game's "
                                                        "Data Export"), MUTED))
            body = QWidget()
            body.setStyleSheet("background: transparent;")
            lines = QVBoxLayout(body)
            lines.setContentsMargins(0, 0, 8, 0)
            lines.setSpacing(2)
            locked = townhall.locked(village)
            sections = ([("Not unlocked yet", [(townhall.NAMES[f], why) for f, why in locked.items()])]
                        if locked else []) + list(townhall.overview(export).items())
            for title, rows in sections:
                if not rows:
                    continue
                lines.addSpacing(8)
                lines.addWidget(tint(CaptionLabel(title.upper()), MUTED))
                for name, detail in rows:
                    row = QHBoxLayout()
                    row.setSpacing(12)
                    label = _wrapping(StrongBodyLabel(name))
                    label.setFixedWidth(170)
                    row.addWidget(label, 0, Qt.AlignTop)
                    row.addWidget(_wrapping(BodyLabel(detail[:1].upper() + detail[1:])), 1, Qt.AlignTop)
                    lines.addLayout(row)
                    lines.addSpacing(4)
            scroll = SmoothScrollArea()
            WheelScroll(scroll)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
            scroll.setWidget(body)
            body.setFixedWidth(456)
            scroll.setFixedHeight(min(body.sizeHint().height(), 440))
            self.viewLayout.addWidget(scroll)
        self.yesButton.setText("Close")
        self.cancelButton.hide()
        self.setClosableOnMaskClicked(True)
        self.widget.setMinimumWidth(520)
        self.widget.setMaximumWidth(620)


SECTION_TITLES = {"attack": "Attack", "search": "Search", "zone": "Deploy zone", "redline": "Red line",
                  "clan": "Clan", "capital": "Clan Capital", "clan_games": "Clan Games", "ranked": "Ranked",
                  "war": "Clan War", "schedule": "Schedule", "human": "Human-like", "walls": "Walls",
                  "upgrade": "Upgrades", "builder": "Builder Base", "bot": "Bot"}
REVIEW_TEXT_MAX = 80


def _review_text(value: Any) -> str:
    """A setting's value as the Review window shows it."""
    if isinstance(value, bool):
        text = tr("On") if value else tr("Off")
    elif isinstance(value, (list, tuple)):
        text = ", ".join(_review_text(v) for v in value) or tr("None")
    elif isinstance(value, dict):
        text = ", ".join(f"{k}: {_review_text(v)}" for k, v in value.items()) or tr("None")
    elif value is None or value == "":
        text = "—"
    else:
        text = str(value)
    return text if len(text) <= REVIEW_TEXT_MAX else text[:REVIEW_TEXT_MAX - 1] + "…"


def review_rows(changed: list, cards: dict, old: Config, new: Config) -> list[tuple[str, str, str, str]]:
    """``snapshots.changes`` as the Review window lists them: (section,
    setting, old value, new value), by section; a setting's name is its
    card's title where the window has one."""
    from farmbot import army

    shown = (form_values(old), form_values(new))
    order = list(SECTION_TITLES)
    rows = []
    for change in sorted(changed, key=lambda c: order.index(c.path.split(".")[0])
                         if c.path.split(".")[0] in order else len(order)):
        section, key = change.path.split(".", 1)
        card = cards.get(change.path)
        name = card.titleLabel.text() if card is not None else key.replace("_", " ").capitalize()
        texts = []
        for values, value in zip(shown, (change.old, change.new)):
            if change.path == "attack.army":
                texts.append(army.describe(value) if value else tr("None"))
            else:
                texts.append(_review_text(values.get(change.path, value)))
        rows.append((tr(SECTION_TITLES.get(section, section.replace("_", " ").capitalize())), name, *texts))
    return rows


class ReviewDialog(BelowTitleBar, MessageBoxBase):
    """Before settings come in from elsewhere (a share code, a saved setup,
    another profile, a restore): each one that changes, from → to. Apply
    or Cancel; nothing to change, only Close."""

    def __init__(self, title: str, rows: list[tuple[str, str, str, str]], army_: list | None, short: set,
                 problems: list[str], root: Path, parent: QWidget):
        from farmbot import army

        super().__init__(parent)
        self.viewLayout.addWidget(SubtitleLabel(title))
        if not rows:
            self.viewLayout.addWidget(_wrapping(BodyLabel("Nothing would change.")))
            self.yesButton.setText("Close")
            self.cancelButton.hide()
        else:
            self.viewLayout.addWidget(_wrapping(tint(CaptionLabel(
                "These settings change. Your emulator, alerts and storages stay as they are. History (under "
                "Share codes) can put them back for 7 days."), MUTED)))
            body = QWidget()
            body.setStyleSheet("background: transparent;")
            lines = QVBoxLayout(body)
            lines.setContentsMargins(0, 0, 8, 0)
            lines.setSpacing(2)
            section = None
            for heading, name, before, after in rows:
                if heading != section:
                    section = heading
                    lines.addSpacing(8)
                    lines.addWidget(tint(CaptionLabel(heading.upper()), MUTED))
                row = QHBoxLayout()
                row.setSpacing(10)
                label = _wrapping(StrongBodyLabel(name))
                label.setFixedWidth(190)
                row.addWidget(label, 0, Qt.AlignTop)
                row.addWidget(_wrapping(tint(BodyLabel(before), MUTED)), 1, Qt.AlignTop)
                row.addWidget(BodyLabel("→"), 0, Qt.AlignTop)
                row.addWidget(_wrapping(BodyLabel(after)), 1, Qt.AlignTop)
                lines.addLayout(row)
                lines.addSpacing(2)
            scroll = SmoothScrollArea()
            WheelScroll(scroll)
            scroll.setWidgetResizable(True)
            scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
            scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
            scroll.setWidget(body)
            body.setFixedWidth(560)
            high = int(parent.window().height() * 0.6) if parent is not None else 440
            scroll.setFixedHeight(max(120, min(body.sizeHint().height(), high)))
            self.viewLayout.addWidget(scroll)
            if problems:
                self.viewLayout.addWidget(_wrapping(tint(CaptionLabel(
                    "This account can't take the whole army:\n" + "\n".join(f"  • {p}" for p in problems)), BAD)))
            self.yesButton.setText("Apply")
            if army_ and army.ENABLED:
                view = PushButton(FIF.PEOPLE, "View army")
                view.clicked.connect(lambda: ArmyDialog(army_, short, root, self.window()).exec())
                self.buttonLayout.insertWidget(0, view)
        self.setClosableOnMaskClicked(True)
        self.widget.setMinimumWidth(620)


class HistoryDialog(BelowTitleBar, MessageBoxBase):
    """The settings kept before each copy, paste or setup load of the last
    week (``snapshots``), newest first, each with Restore."""

    def __init__(self, snaps: list, parent: QWidget):
        super().__init__(parent)
        self.chosen = None
        self.restore_buttons: list[QAbstractButton] = []
        self.viewLayout.addWidget(SubtitleLabel("History"))
        if not snaps:
            self.viewLayout.addWidget(_wrapping(BodyLabel("No copies or pastes in the last 7 days.")))
        else:
            self.viewLayout.addWidget(_wrapping(tint(CaptionLabel(
                "Your settings before each copy, paste or setup load, kept 7 days. Restore puts back only "
                "what that one changed, and can be undone here too."), MUTED)))
        for snap in snaps:
            row = QHBoxLayout()
            row.setSpacing(12)
            words = QVBoxLayout()
            words.setSpacing(0)
            words.addWidget(_wrapping(StrongBodyLabel(snap.label)))
            count = len(snap.values)
            when = datetime.fromtimestamp(snap.time).strftime("%d %b %H:%M")
            words.addWidget(tint(CaptionLabel(f"{when} · {count} setting" if count == 1 else
                                              f"{when} · {count} settings"), MUTED))
            row.addLayout(words, 1)
            button = PushButton(FIF.HISTORY, "Restore")
            button.clicked.connect(lambda _=False, chosen=snap: self._choose(chosen))
            self.restore_buttons.append(button)
            row.addWidget(button, 0, Qt.AlignVCenter)
            self.viewLayout.addLayout(row)
        self.yesButton.setText("Close")
        self.cancelButton.hide()
        self.setClosableOnMaskClicked(True)
        self.widget.setMinimumWidth(480)

    def _choose(self, snap) -> None:
        self.chosen = snap
        self.accept()


class ArmyDialog(BelowTitleBar, MessageBoxBase):
    """An army to look over: each unit's picture, count and name, by kind;
    the ones this account can't take all of in red."""

    KIND_TITLES = {"troop": "Troops", "spell": "Spells", "siege": "Siege machines", "hero": "Heroes"}

    def __init__(self, army_: list, short: set, root: Path, parent: QWidget):
        from farmbot import army
        from farmbot.tasks.army import picture_name

        super().__init__(parent)
        self.pictures: list[QLabel] = []
        self.viewLayout.addWidget(SubtitleLabel("Army"))
        for kind in army.KINDS:
            units = [e for e in army_ if army.kind_of(e["id"]) == kind]
            if not units:
                continue
            self.viewLayout.addWidget(tint(CaptionLabel(self.KIND_TITLES[kind].upper()), MUTED))
            grid = QGridLayout()
            grid.setHorizontalSpacing(12)
            grid.setVerticalSpacing(2)
            for i, entry in enumerate(units):
                cell = QVBoxLayout()
                cell.setSpacing(2)
                picture = QLabel()
                picture.setFixedSize(48, 48)
                image = QPixmap(str(Path(root) / "army" / f"{picture_name(entry['id'])}.png"))
                if image.isNull():
                    image = QPixmap(48, 48)
                    image.fill(QColor("#80808060"))
                picture.setPixmap(image.scaled(48, 48, Qt.KeepAspectRatio, Qt.SmoothTransformation))
                self.pictures.append(picture)
                cell.addWidget(picture, 0, Qt.AlignHCenter)
                if kind != "hero":
                    cell.addWidget(StrongBodyLabel(f"×{entry.get('count', 1)}"), 0, Qt.AlignHCenter)
                name = _wrapping(CaptionLabel(army.name_of(entry["id"])))
                name.setFixedWidth(84)
                name.setAlignment(Qt.AlignHCenter)
                if entry["id"] in short:
                    tint(name, BAD)
                    name.setToolTip("This account can't take it all")
                cell.addWidget(name, 0, Qt.AlignHCenter)
                grid.addLayout(cell, i // 6, i % 6, Qt.AlignTop)
            self.viewLayout.addLayout(grid)
            self.viewLayout.addSpacing(6)
        if short:
            self.viewLayout.addWidget(_wrapping(tint(CaptionLabel(
                "In red: this account can't take all of it (not unlocked, or no room). The bot builds what it can."),
                BAD)))
        self.yesButton.setText("Close")
        self.cancelButton.hide()
        self.setClosableOnMaskClicked(True)
        self.widget.setMinimumWidth(560)


class SuggestedDialog(BelowTitleBar, MessageBoxBase):
    """The suggested search amounts for every Town Hall, yours marked."""

    def __init__(self, town_hall: int | None, parent: QWidget):
        from farmbot.config import MAX_TOWN_HALL, town_hall_minimums

        super().__init__(parent)
        self.viewLayout.addWidget(SubtitleLabel("Suggested amounts"))
        self.viewLayout.addWidget(_wrapping(tint(CaptionLabel(
            "What a base must offer to be attacked, by your Town Hall: about 1 base in 4 does, from the bases "
            "COCFARM's farms searched. Dark elixir stays 0: with \"Any one is enough\" off, a base would need "
            "it as well."), MUTED)))
        grid = QGridLayout()
        grid.setHorizontalSpacing(28)
        grid.setVerticalSpacing(4)
        for col, title in enumerate(("Town Hall", "Gold", "Elixir", "Dark elixir")):
            grid.addWidget(tint(CaptionLabel(title.upper()), MUTED), 0, col, Qt.AlignRight if col else Qt.AlignLeft)
        self.rows: dict[int, list[QLabel]] = {}
        for th in range(1, MAX_TOWN_HALL + 1):
            amounts = town_hall_minimums(th)
            yours = th == town_hall
            kind = StrongBodyLabel if yours else BodyLabel
            cells = [kind(f"{th}  (yours)" if yours else str(th)),
                     *(kind(f"{amounts[k]:,}") for k in ("gold", "elixir", "dark"))]
            for col, cell in enumerate(cells):
                if yours:
                    tint(cell, ACCENT)
                grid.addWidget(cell, th, col, Qt.AlignRight if col else Qt.AlignLeft)
            self.rows[th] = cells
        self.viewLayout.addLayout(grid)
        self.yesButton.setText("Close")
        self.cancelButton.hide()
        self.setClosableOnMaskClicked(True)
        self.widget.setMinimumWidth(460)
        self.widget.setMaximumWidth(560)


class WhatsNewDialog(BelowTitleBar, MessageBoxBase):
    """What changed in the versions since the player last looked."""

    def __init__(self, notes: list[tuple[str, list[tuple[str, str, str]]]], parent: QWidget):
        from farmbot.whatsnew import KINDS

        super().__init__(parent)
        title = f"What's new in COCFARM {notes[0][0]}" if len(notes) == 1 else "What's new in COCFARM"
        self.viewLayout.addWidget(SubtitleLabel(title))
        # Several versions at once can be taller than the window: they scroll.
        body = QWidget()
        body.setStyleSheet("background: transparent;")
        lines = QVBoxLayout(body)
        lines.setContentsMargins(0, 0, 8, 0)
        for version, changes in notes:
            if len(notes) > 1:
                lines.addSpacing(6)
                lines.addWidget(StrongBodyLabel(f"Version {version}"))
            for kind in KINDS:
                here = [(headline, detail) for k, headline, detail in changes if k == kind]
                if not here:
                    continue
                lines.addSpacing(4)
                section = CaptionLabel(kind.upper())
                tint(section, MUTED)
                lines.addWidget(section)
                for headline, detail in here:
                    lines.addWidget(_wrapping(StrongBodyLabel(f"•  {headline}")))
                    if detail:
                        text = _wrapping(BodyLabel(detail))
                        text.setContentsMargins(18, 0, 0, 4)
                        tint(text, MUTED)
                        lines.addWidget(text)
        scroll = SmoothScrollArea()
        WheelScroll(scroll)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; background: transparent; }")
        scroll.setWidget(body)
        body.setFixedWidth(456)  # the window's width less its margins and the scroll bar
        scroll.setFixedHeight(min(body.sizeHint().height(), 420))
        self.viewLayout.addWidget(scroll)
        self.yesButton.setText("Got it")
        self.cancelButton.hide()
        self.setClosableOnMaskClicked(True)  # a click anywhere outside closes it too
        self.widget.setMinimumWidth(520)
        self.widget.setMaximumWidth(620)


class AccountsPanel(QWidget):
    """The Farms page's list, by farm: each farm (an emulator instance) with
    the accounts it plays under it: the one in its game now and, with
    "Switch accounts when full" on, the others of its Switch ID list. Then
    "Other accounts" (profiles no farm plays) and "Other emulator instances"
    (instances that aren't farms). An account's row stars its profile (new
    accounts start from its settings), copies its settings to another,
    renames or deletes it."""

    OTHER = "\0accounts"  # the "Other accounts" group's key (no farm's key starts with \0)
    SPARE = "\0spare"  # the "Other emulator instances" group's key

    def __init__(self, hub: FarmbotWindow, page: FarmsPage | None = None):
        super().__init__()
        self.main = hub  # farm 1's window (not self.window: QWidget.window() is taken)
        self.page = page
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8)
        self.list = QWidget()
        self.rows = QVBoxLayout(self.list)  # a group each
        self.rows.setContentsMargins(0, 0, 0, 0)
        self.rows.setSpacing(12)
        layout.addWidget(self.list)
        self.footer = CaptionLabel()
        self.footer.setWordWrap(True)
        tint(self.footer, MUTED)
        layout.addWidget(self.footer)
        self.folded: set[str | int] = set()  # the groups folded away
        self.groups: dict[str | int, QWidget] = {}  # a farm's by its number
        self._shown: tuple | None = None

    def _farms(self) -> list[int]:
        return list(self.page.rows) if self.page is not None else instances.numbers()

    def _here(self) -> int:
        """The farm the window with this page shows (its pill is green, the others' red)."""
        return self.page.owner.farm if self.page is not None else self.main.farm

    @staticmethod
    def _profile_for(name: str, names: list[str]) -> str | None:
        """The profile for an account of a Switch ID list (named after its village), if there's one."""
        from farmbot.tasks.switch_account import simple

        wanted = simple(name)
        return next((n for n in names if simple(n) == wanted), None)

    def arrangement(self) -> tuple[list[str], dict[int, list[str]], list[str]]:
        """The profiles; each farm's accounts (its profile now first, then the
        others of its emulator's Switch ID list: a profile's name where one
        matches, else the village's name as the list shows it); and the
        profiles no farm has."""
        names = sorted(self.main.profiles.names(), key=str.lower)
        played: dict[int, list[str]] = {}
        for n in self._farms():
            info = self.main.farm_accounts(n)
            found = [info.active] if info.active else []
            for listed in info.switch_list:  # (the emulator's other accounts)
                name = self._profile_for(listed, names) or listed
                if name not in found:
                    found.append(name)
            played[n] = found
        others = [name for name in names if not any(name in found for found in played.values())]
        return names, played, others

    def refresh(self, force: bool = True) -> None:
        names, played, others = self.arrangement()
        running = {n for n in instances.numbers() if self.main.farm_running(n)}
        switching = instances.switching()
        listed = {n: len(self.main.farm_accounts(n).switch_list) for n in played}
        full = {n: self._full_on(n) for n in played}
        spares = [id(spare) for spare in self.page.spares] if self.page is not None else []
        rows = [id(row) for row in self.page.rows.values()] if self.page is not None else []
        shown = (tuple(names), tuple((k, tuple(v)) for k, v in played.items()), tuple(others),
                 switching, tuple(listed.items()), tuple((n, tuple(sorted(f))) for n, f in full.items()),
                 tuple(sorted(running)), self.main.config.profiles.default,
                 tuple(spares), tuple(rows), self._here(), tuple(sorted(self.main.open_farms)))
        if not force and shown == self._shown:
            return
        self._shown = shown
        # The farms' rows go in the new groups: off the old ones before those go.
        moving = [*self.page.rows.values(), *self.page.spares] if self.page is not None else []
        for widget in moving:
            widget.setParent(self.list)
        while self.rows.count():
            widget = self.rows.takeAt(0).widget()
            if widget is not None:
                widget.hide()  # gone now, not when Qt gets round to deleting it
                widget.deleteLater()
        self.groups = {}
        page_rows = self.page.rows if self.page is not None else {}
        users = {name: [n for n in played if self.main.farm_profile(n) == name] for name in names}
        for n, found in played.items():
            if n not in page_rows:
                continue
            now = self.main.farm_profile(n)
            lines: list[QWidget] = [self._can_switch(n, listed[n], switching)]
            for name in found:
                if name in names:
                    lines.append(self._row(name, names, users[name], running, playing=name == now,
                                           farming=n in running, full=name in full[n]))
                else:
                    lines.append(self._unseen(name))
            if not found:
                lines.append(tint(CaptionLabel("Its account shows here once it has played."), MUTED))
            self._add_group(n, page_rows[n], lines, "")
        if others:
            self._add_group(self.OTHER, self._header("…", "Other accounts", len(others), "account",
                                                     "Accounts no farm plays now", tone=MUTED),
                            [self._row(name, names, users[name], running) for name in others], "")
        spare_rows = list(self.page.spares if self.page else [])
        if spare_rows:
            self._add_group(self.SPARE, self._header("+", "Other emulator instances", len(spare_rows), "instance",
                                                     "Instances COCFARM found that aren't farms: switch one on to "
                                                     "farm with it", tone=MUTED),
                            spare_rows, "")
        self.footer.setText(f"{STAR_ON} Star an account and new accounts start from its settings. A running "
                            "farm's account can't be renamed or deleted.")

    def _full_on(self, n: int) -> set[str]:
        """The accounts farm ``n`` found full this run (Switch accounts when full)."""
        window = self.main.farm_window(n, create=False)
        return set(window.full_accounts) if window is not None else set()

    def _can_switch(self, n: int, accounts: int, switching: bool) -> QWidget:
        """Whether a farm's emulator can switch accounts: the accounts its
        game's Switch ID list held when last read."""
        line = QWidget()
        row = QHBoxLayout(line)
        row.setContentsMargins(12, 0, 8, 0)
        row.setSpacing(8)
        icon = IconWidget(FIF.SYNC if accounts >= 2 else FIF.PEOPLE)
        icon.setFixedSize(14, 14)
        row.addWidget(icon)
        if accounts >= 2:
            text = (f"Can switch between {accounts} accounts" if switching
                    else f"Can switch between {accounts} accounts (Switch accounts when full is off)")
        elif accounts == 1:
            text = "One account on this emulator: it can't switch"
        elif switching:
            text = "Its accounts are read the next time it starts"
        else:
            text = "Not known yet if it can switch accounts: turn on Switch accounts when full"
        label = CaptionLabel(text)
        row.addWidget(label if accounts >= 2 and switching else tint(label, MUTED), 1)
        if accounts:  # (an account added to the game since: read again)
            again = TransparentPushButton(FIF.ROTATE, "Read again")
            again.setToolTip("Forget the accounts saved for this emulator: they're read again the next time "
                             "its farm is in its village (an account added to the game shows then)")
            again.clicked.connect(lambda: self.main.read_switch_list_again(n))
            row.addWidget(again)
        return line

    def _unseen(self, name: str) -> QWidget:
        """An account of a farm's Switch ID list the bot hasn't played yet (no profile)."""
        card = SimpleCardWidget()
        card.account = name
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 8, 8, 8)
        row.setSpacing(12)
        row.addWidget(avatar(name, 32))
        about = QVBoxLayout()
        about.setSpacing(2)
        about.addWidget(StrongBodyLabel(name))
        about.addWidget(tint(CaptionLabel("Not played yet: its profile is made when it's first played"), MUTED))
        row.addLayout(about, 1)
        return card

    def _add_group(self, key: str | int, header: QWidget, farms: list[QWidget], empty: str) -> None:
        group = QWidget()
        column = QVBoxLayout(group)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        column.addWidget(header)
        body = QWidget()
        inside = QVBoxLayout(body)
        inside.setContentsMargins(28, 0, 0, 0)  # under the account, set in
        inside.setSpacing(6)
        for row in farms:
            inside.addWidget(row)
            row.show()
        if not farms:
            inside.addWidget(tint(CaptionLabel(empty), MUTED))
        column.addWidget(body)
        folded = key in self.folded
        body.setVisible(not folded)
        fold = header.findChild(TransparentToolButton, "fold")
        if fold is not None:
            fold.setIcon(gui_lang.onward(FIF.CHEVRON_RIGHT_MED) if folded else FIF.CHEVRON_DOWN_MED)
            fold.clicked.connect(lambda _=False, k=key, b=body, f=fold: self._fold(k, b, f))
        group.body = body
        group.accounts = [w.account for w in farms if hasattr(w, "account")]
        self.groups[key] = group
        self.rows.addWidget(group)

    def _fold(self, key: str, body: QWidget, button: QWidget) -> None:
        folded = not body.isHidden()  # (isVisible: also whether the page is on screen)
        body.setVisible(not folded)
        (self.folded.add if folded else self.folded.discard)(key)
        button.setIcon(gui_lang.onward(FIF.CHEVRON_RIGHT_MED) if folded else FIF.CHEVRON_DOWN_MED)
        button.setToolTip("Show its farms" if folded else "Fold its farms away")

    def _fold_button(self) -> TransparentToolButton:
        fold = TransparentToolButton(FIF.CHEVRON_DOWN_MED)
        fold.setObjectName("fold")
        fold.setFixedSize(28, 28)
        fold.setToolTip("Fold its farms away")
        return fold

    def _header(self, letter: str, name: str, count: int, noun: str, about_text: str, tone=None,
                here: bool = False) -> QWidget:
        """A group's header that isn't an account's: Not assigned, Other emulator instances."""
        card = SimpleCardWidget()
        row = QHBoxLayout(card)
        row.setContentsMargins(4, 10, 8, 10)
        card.setMinimumHeight(66)
        row.setSpacing(12)
        row.addWidget(self._fold_button())
        row.addWidget(avatar(letter))
        about = QVBoxLayout()
        about.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        title = StrongBodyLabel(name)
        title.setStyleSheet("font-size: 15px;")
        top.addWidget(title)
        if count:
            label = f"{count} {noun}{'s' * (count != 1)}"
            top.addWidget(pill(label, MUTED, "rgba(128,128,128,0.16)") if tone is MUTED
                          else pill(label, *here_colours(here)))
        top.addStretch(1)
        about.addLayout(top)
        about.addWidget(tint(CaptionLabel(about_text), MUTED))
        row.addLayout(about, 1)
        return card

    def _busy(self, name: str, running: set[int] | None = None) -> bool:
        """A running farm plays with this profile's settings."""
        running = running if running is not None else {n for n in instances.numbers() if self.main.farm_running(n)}
        return any(n in running for n in self.main.farms_using(name))

    def _row(self, name: str, names: list[str], users: list[int], running: set[int],
             playing: bool = False, farming: bool = False, full: bool = False) -> QWidget:
        """An account's profile, under the farm that plays it (``playing``: the
        farm's account, in its game now while ``farming``, else the last one
        it played; ``full``: found full this run) or under Other accounts."""
        starred = name == self.main.config.profiles.default
        busy = any(n in running for n in users)
        card = SimpleCardWidget()
        card.account = name
        row = QHBoxLayout(card)
        row.setContentsMargins(12, 8, 8, 8)
        card.setMinimumHeight(58)
        row.setSpacing(12)
        row.addWidget(avatar(name, 32))
        about = QVBoxLayout()
        about.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        title = StrongBodyLabel(name)
        title.setStyleSheet("font-size: 15px;")
        top.addWidget(title)
        if playing and farming:
            top.addWidget(pill("Playing now", *here_colours(True)))
        elif playing:
            top.addWidget(pill("Last played", MUTED, "rgba(128,128,128,0.16)"))
        if full:
            top.addWidget(pill("Full", STAR, "rgba(245,197,66,0.18)"))
        if starred:
            top.addWidget(pill(f"{STAR_ON} Default", STAR, "rgba(245,197,66,0.18)"))
        top.addStretch(1)
        about.addLayout(top)
        seen = QHBoxLayout()
        seen.setSpacing(6)
        picture = self._name_picture(name)
        if picture is None:
            seen.addWidget(tint(CaptionLabel("Not seen in the game yet"), MUTED))
        else:
            seen.addWidget(tint(CaptionLabel("In game:"), MUTED))
            seen.addWidget(picture)
        seen.addStretch(1)
        about.addLayout(seen)
        row.addLayout(about, 1)
        star = TransparentPushButton(STAR_ON if starred else STAR_OFF)
        star.setFixedSize(36, 36)
        tint(star, STAR if starred else MUTED, "font-size: 20px; background: transparent; border: none;")
        star.setToolTip("New accounts start from this profile's settings (click to unstar)" if starred
                        else "Star: new accounts start from this profile's settings")
        star.clicked.connect(lambda _=False: self._star("" if starred else name))
        row.addWidget(star)
        more = TransparentToolButton(FIF.MORE)
        more.setToolTip("Copy, rename, delete")
        more.clicked.connect(lambda _=False, b=more: self._more(name, names, b, busy))
        row.addWidget(more)
        return card

    def _name_picture(self, name: str) -> QLabel | None:
        """The player name as the game shows it (the picture the bot matches),
        in the theme's text colour."""
        mask = self.main.profiles.mask(name)
        if mask is None:
            return None
        colour = QColor(str(TEXT))
        rgba = np.zeros((*mask.shape, 4), np.uint8)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = colour.red(), colour.green(), colour.blue()
        rgba[..., 3] = mask
        image = QImage(rgba.data, mask.shape[1], mask.shape[0], mask.shape[1] * 4, QImage.Format_RGBA8888).copy()
        picture = QLabel()
        picture.setPixmap(QPixmap.fromImage(image).scaledToHeight(16, Qt.SmoothTransformation))
        picture.setToolTip("The name the bot looks for in the game")
        return picture

    def _more(self, name: str, names: list[str], button: QWidget, busy: bool) -> None:
        menu = RoundMenu(parent=self)
        copy_to = RoundMenu(f"Copy {name}'s settings to", self)
        copy_to.setIcon(FIF.COPY)
        others = [n for n in names if n != name]
        for other in others:
            action = Action(FIF.PEOPLE, other)
            action.setEnabled(not self._busy(other))
            action.triggered.connect(lambda _=False, o=other: self._copy(name, o))
            copy_to.addAction(action)
        if others:
            menu.addMenu(copy_to)
        else:
            none = Action(FIF.COPY, "Copy settings to… (no other profile yet)")
            none.setEnabled(False)
            menu.addAction(none)
        rename = Action(FIF.EDIT, "Rename")
        rename.setEnabled(not busy)
        rename.triggered.connect(lambda _=False: self._rename(name))
        menu.addAction(rename)
        menu.addSeparator()
        delete = Action(FIF.DELETE, "Delete")
        delete.setEnabled(not busy)
        delete.triggered.connect(lambda _=False: self._delete(name))
        menu.addAction(delete)
        menu.exec(button.mapToGlobal(button.rect().bottomLeft()))

    def _done(self) -> None:
        self.main.refresh_farm_pages()

    def _star(self, name: str) -> None:
        for n in instances.numbers():  # each farm's file has the star: new accounts there start from it too
            self.main.edit_farm(n, lambda c: setattr(c.profiles, "default", name))
        self._done()

    def _copy(self, source: str, target: str) -> None:

        main = self.main
        for window in main.farm_windows().values():
            window._flush_save()
        try:
            before, after = main.profiles.copied(source, target, load_config(main.config_path))
        except (OSError, ValueError) as exc:
            notice(InfoBarIcon.ERROR, "Couldn't copy", str(exc), duration=6000, parent=main)
            return
        changed = snapshots.changes(before, after)
        wanted = after.attack.army if any(c.path == "attack.army" for c in changed) else []
        box = ReviewDialog(f"Copy {source}'s settings to {target}?",
                           review_rows(changed, getattr(main, "cards", {}), before, after), wanted or None, set(), [],
                           main.library().root, main)
        if not box.exec() or not changed:
            return
        # Read again: a farm on the account can save (its storages, say) while the window is open.
        for window in main.farm_windows().values():
            window._flush_save()
        try:
            before, after = main.profiles.copied(source, target, load_config(main.config_path))
            if snapshots.changes(before, after) != changed:
                raise ValueError(f"{source}'s or {target}'s settings changed meanwhile: copy again to see them.")
            main.profiles.save(target, after)
        except (OSError, ValueError) as exc:
            notice(InfoBarIcon.ERROR, "Couldn't copy", str(exc), duration=6000, parent=main)
            return
        try:
            snapshots.record(snapshots.path_for(main.config_path), target, f"Copied from {source}", changed)
        except OSError:
            log.warning("Settings history not saved", exc_info=True)
            notice(InfoBarIcon.WARNING, "No undo saved", "The settings history couldn't be written, so History "
                   "can't undo this one.", duration=6000, parent=main)
        for n in main.farms_using(target):
            window = main.farm_window(n, create=False)
            if window is not None:
                window._use_profile(target)  # show its new settings
        notice(InfoBarIcon.SUCCESS, "Copied", f"{target} now has {source}'s settings.", duration=4000, parent=main)
        self._done()

    def _rename(self, name: str) -> None:
        box = NameDialog(f"Rename {name}", name, self.main)
        if not box.exec() or box.edit.text().strip() == name:
            return
        main = self.main
        for window in main.farm_windows().values():
            window._flush_save()
        try:
            new = main.profiles.rename(name, box.edit.text())
        except (OSError, ValueError) as exc:
            notice(InfoBarIcon.ERROR, "Couldn't rename", str(exc), duration=6000, parent=main)
            return
        _history_kept(lambda f: snapshots.rename(f, name, new), main.config_path)

        def renamed(config: Config) -> None:
            if config.profiles.active == name:
                config.profiles.active = new
            if config.profiles.default == name:
                config.profiles.default = new

        for n in instances.numbers():
            main.edit_farm(n, renamed)
        self._done()

    def _delete(self, name: str) -> None:
        box = Confirm(f"Delete {name}?", "Its settings go. If the bot sees that account again, it makes a new "
                      "profile for it from the starred profile's settings.", self.main)
        box.yesButton.setText("Delete")
        if not box.exec():
            return
        main = self.main
        for n in main.farms_using(name):
            window = main.farm_window(n, create=False)
            if window is not None:
                window._use_profile("")
            else:
                main.edit_farm(n, lambda c: setattr(c.profiles, "active", ""))
        for n in instances.numbers():
            main.edit_farm(n, lambda c: setattr(c.profiles, "default", "") if c.profiles.default == name else None)
        main.profiles.delete(name)
        _history_kept(lambda f: snapshots.forget(f, name), main.config_path)
        self._done()


class FarmRow(SimpleCardWidget):
    """One farm on the Farms page: its emulator instance and account, what
    it's doing, its on/off switch; show it in this window or one of its own."""

    def __init__(self, page: FarmsPage, n: int):
        super().__init__()
        self.page, self.hub, self.n = page, page.hub, n
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 10, 10, 10)
        row.setSpacing(12)
        self.setMinimumHeight(72)
        try:
            window = self._window()
            device = window.config.device if window is not None else instances.device_of(n)
        except (OSError, ValueError):
            device = DeviceConfig()
        self.picture = emulator_picture(device.mode, device.ldplayer if device.mode == "ldplayer" else "")
        row.addWidget(self.picture)
        about = QVBoxLayout()
        about.setSpacing(4)
        top = QHBoxLayout()
        top.setSpacing(8)
        self.title = QLabel(f"Farm {n}")  # a pill: green on the farm this window shows, red on the others
        top.addWidget(self.title)
        self.chip = QLabel()
        top.addWidget(self.chip)
        self.open_label = open_pill("This farm's emulator instance is open on this PC now")
        self.open_label.hide()
        top.addWidget(self.open_label)
        top.addStretch(1)
        about.addLayout(top)
        self.what = tint(CaptionLabel(), MUTED)
        about.addWidget(self.what)
        self.doing = CaptionLabel()
        self.doing.setWordWrap(True)
        about.addWidget(self.doing)
        row.addLayout(about, 1)
        self.switch = SwitchButton()
        self.switch.setOnText("")
        self.switch.setOffText("")
        self.switch.setToolTip("Picked: Start farms it")
        self.switch.checkedChanged.connect(self._switched)
        row.addWidget(self.switch)
        # Stop it from here, without showing it in this window first.
        self.stop_button = PushButton(FIF.PAUSE, "Stop")
        self.stop_button.setMinimumWidth(110)
        self.stop_button.clicked.connect(self._stop)
        row.addWidget(self.stop_button)
        self.view_button = PushButton(FIF.VIEW, "View")
        self.view_button.setMinimumWidth(110)
        self.view_button.clicked.connect(lambda: self.hub.view_farm(self.n, self.page.owner))
        row.addWidget(self.view_button)
        self.own_button = TransparentToolButton(FIF.FULL_SCREEN)
        self.own_button.setToolTip("Open in a window of its own (closing that window switches the farm off)")
        self.own_button.clicked.connect(lambda: self.hub.open_separately(self.n))
        row.addWidget(self.own_button)
        self.remove_button = TransparentToolButton(FIF.DELETE)
        self.remove_button.setToolTip("Remove this farm (its attack history is kept)")
        self.remove_button.clicked.connect(self._remove)
        row.addWidget(self.remove_button)
        if n == 1:  # COCFARM's own: never removed (its place kept, so the rows line up)
            policy = self.remove_button.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            self.remove_button.setSizePolicy(policy)
            self.remove_button.hide()
        self.refresh()

    def _window(self, create: bool = False):
        return self.hub.farm_window(self.n, create=create)

    def refresh(self) -> None:
        window = self._window()
        running = window is not None and window._running()
        account = self.hub.farm_profile(self.n)
        self.title.setText(f"Farm {self.n}")  # its account: the group it's in
        try:
            device = window.config.device if window is not None else instances.device_of(self.n)
            self.what.setText(instances.describe(device) + ("" if account else " · its account is found when it "
                                                                                 "first plays"))
        except (OSError, ValueError) as exc:
            self.what.setText(f"Its settings can't be read: {exc}")
        if window is not None and (running or window.status_now.state == "problem"):
            status = window.status_now
            fg, bg = STATES[status.state]
            word = ("Switching off" if window.switching_off() else
                    "Paused" if running and window.pause_event.is_set() else status.word)
            self.chip.setText(f"{status.symbol}  {word}")
            attacks = window.stats["attacks"]
            self.doing.setText(status.headline + (f" · {attacks} attack{'s' * (attacks != 1)}" if attacks else ""))
        else:
            fg, bg = STATES["stopped"]
            self.chip.setText("Stopped")  # (not "Off": its switch beside says whether Start farms it)
            attacks = window.stats["attacks"] if window is not None else 0
            self.doing.setText(f"{attacks} attack{'s' * (attacks != 1)} this session" if attacks else "")
        self.chip.setStyleSheet(f"color: {fg}; background: {bg}; border-radius: 9px; padding: 1px 10px; "
                                "font-weight: 600;")
        self.doing.setVisible(bool(self.doing.text()))
        self.open_label.setVisible(self.n in self.hub.open_farms)
        stopping = running and window.switching_off()
        if running and not stopping and self.n not in self.page.picked:  # started from its own window
            instances.pick(self.n)
            self.page.picked.append(self.n)
        self.switch.blockSignals(True)
        self.switch.setChecked(self.n in self.page.picked)
        self.switch.blockSignals(False)
        here = self.page.owner.farm == self.n
        tone, fill = here_colours(here)
        tint(self.title, tone, f"background: {fill}; border-radius: 9px; padding: 1px 10px; font-size: 14px; "
                               "font-weight: 600;")
        self.title.setToolTip("This window shows this farm" if here else "")
        self.view_button.setText("Showing" if here else "View")
        self.view_button.setEnabled(not here)
        self.view_button.setToolTip("This window shows this farm" if here else "Show this farm in this window")
        separate = window is not None and window.separate and window.isVisible()
        self.own_button.setEnabled(not here and not separate)
        self.remove_button.setEnabled(not running)
        self.stop_button.setVisible(running)
        if stopping:
            self.stop_button.setText("Stop now")
            self.stop_button.setIcon(FIF.CLOSE)
            self.stop_button.setToolTip("Stop straight away, even in the middle of a battle")
        else:
            self.stop_button.setText("Stop")
            self.stop_button.setIcon(FIF.PAUSE)
            self.stop_button.setToolTip("Stop this farm once its current action is done (it stays picked for "
                                        "Start)")

    def _stop(self) -> None:
        """First press: stop after the current action; a second: straight away."""
        window = self._window()
        if window is None or not window._running():
            return
        if window.switching_off():
            window.stop_now()
        else:
            window.stop_soon()
        self.page.refresh()

    def _switched(self, on: bool) -> None:
        """Picks the farm for Start; while farms are farming, it starts or stops this one too."""
        instances.pick(self.n, on)
        self.page.picked = instances.picked()
        if self.page.farming():
            window = self._window()
            if on and not (window is not None and window._running()):
                self.hub.start_farm(self.n)
            elif not on and window is not None and window._running():
                window.stop_soon()
        self.page.refresh()

    def _remove(self) -> None:
        box = Confirm(f"Remove farm {self.n}?", "COCFARM stops using that emulator instance (the instance itself "
                      "stays in the emulator). Its attack history is kept in the instances folder.", self.page.owner)
        box.yesButton.setText("Remove")
        if box.exec():
            self.hub.remove_farm(self.n)


RESTART_WAITS = (10 * 60, 20 * 60, 40 * 60)  # seconds before a stopped farm starts again: 1st, 2nd, 3rd time
RESTARTS_MOST = len(RESTART_WAITS)  # restarts in RESTART_WINDOW; more, and it stays stopped
RESTART_WINDOW = 2 * 3600
NEEDS_YOU = ("another COCFARM window", "was not found", "has no instance", "is not running. Start it")


def restart_wait(exc: Exception, restarts: list[float], now: float) -> float | None:
    """How long before a farm stopped by ``exc`` starts again by itself, or
    None to leave it stopped: what restarting can't fix (no login, no game, another
    farm on the account, a maintenance break that never ended), or too many
    restarts lately (``restarts``: when the earlier ones were)."""
    from farmbot import bot, screens
    from farmbot.device import GameNotInstalled

    if isinstance(exc, (screens.NotLoggedIn, screens.MaintenanceBreak, bot.SameAccount, GameNotInstalled)):
        return None
    # What needs you: another COCFARM on it, an emulator or instance missing,
    # or one COCFARM may not start (Open the emulator automatically is off).
    if any(words in str(exc) for words in NEEDS_YOU):
        return None
    recent = [t for t in restarts if now - t < RESTART_WINDOW]
    if len(recent) >= RESTARTS_MOST:
        return None
    return RESTART_WAITS[len(recent)]


def _needs_emulator_restart(exc: BaseException) -> bool:
    """True only when the failure came from ADB or the emulator itself (not game/search glitches)."""
    from farmbot.device import DeviceError

    cur: BaseException | None = exc
    for _ in range(5):
        if cur is None:
            break
        if isinstance(cur, DeviceError) or type(cur).__name__ == "GaveUp":
            return True
        cur = cur.__cause__ or cur.__context__
    return False


def _rolling_restart_wait(exc: BaseException) -> int:
    """Cooldown in seconds for 24x7 auto-recovery once RESTARTS_MOST is exceeded."""
    return int(RESTART_WAITS[-1] if _needs_emulator_restart(exc) else RESTART_WAITS[0])


class SpareRow(SimpleCardWidget):
    """An emulator instance on this PC that no farm plays yet. Switching it
    on makes it a farm (with the last farm's settings), picked."""

    def __init__(self, page: FarmsPage, choice: instances.Choice, clash: int | None = None):
        super().__init__()
        self.page, self.hub, self.choice = page, page.hub, choice
        row = QHBoxLayout(self)
        row.setContentsMargins(12, 10, 10, 10)
        row.setSpacing(12)
        self.setMinimumHeight(72)
        row.addWidget(emulator_picture(choice.mode, choice.install))
        about = QVBoxLayout()
        about.setSpacing(4)
        self.title = StrongBodyLabel(_instance_name(choice))
        self.title.setStyleSheet("font-size: 15px;")
        about.addWidget(self.title)
        what = (f"its connection port is farm {clash}'s instance's: the two can't farm at the same time"
                if clash is not None else "not a farm yet: switch it on to farm with it")
        about.addWidget(tint(CaptionLabel(f"{choice.emulator} · {what}"), MUTED))
        row.addLayout(about, 1)
        self.switch = SwitchButton()
        self.switch.setOnText("")
        self.switch.setOffText("")
        self.switch.setToolTip("Make it a farm, picked for Start")
        if clash is not None:  # (a new instance, from New instance, gets a port of its own)
            self.switch.setEnabled(False)
            self.switch.setToolTip(f"Its port is farm {clash}'s: make a new instance instead (New instance)")
        self.switch.checkedChanged.connect(self._switched)
        row.addWidget(self.switch)
        self.delete_button = TransparentToolButton(FIF.DELETE)
        if instances.can_delete(choice):
            self.delete_button.setToolTip("Delete this emulator instance (it asks first)")
            self.delete_button.clicked.connect(lambda: self.hub.delete_instance(self.choice))
        elif choice.mode == "bluestacks":
            self.delete_button.setToolTip("Delete it in BlueStacks' Multi-Instance Manager")
            self.delete_button.clicked.connect(self.hub.open_bluestacks_manager)
        else:  # the emulator's first instance: its own
            self.delete_button.setEnabled(False)
            self.delete_button.setToolTip("The emulator's first instance can't be deleted")
        row.addWidget(self.delete_button)

    def _switched(self, on: bool) -> None:
        if not on:
            return
        farming = self.page.farming()
        n = self.hub.add_farm(self.choice.device(), quiet=True)
        if n is None:
            self.switch.blockSignals(True)
            self.switch.setChecked(False)
            self.switch.blockSignals(False)
        elif farming:  # farms are running: this one joins them
            self.hub.start_farm(n)


class FarmsPage(Page):
    """Several accounts at once (``farmbot/instances.py``): every farm, each
    switched on or off here, and every account's profile. Each farm's window
    has this page; ``owner`` is the window it's in."""

    def __init__(self, owner: FarmbotWindow):
        super().__init__("Farms", "Farms", "Each farm is an emulator instance, with the accounts it plays under "
                         "it. Switch farms on, then press Start.", badge="Beta")
        self.owner = owner
        self.hub = owner.hub or owner
        top = QWidget()
        top.setStyleSheet("background: transparent;")
        head = QHBoxLayout(top)
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(12)
        self.summary = StrongBodyLabel()
        head.addWidget(self.summary)
        head.addStretch(1)
        self.all_button = PrimaryPushButton(FIF.PLAY, "Start")
        self.all_button.setMinimumWidth(130)
        self.all_button.clicked.connect(self._start_or_stop_all)
        head.addWidget(self.all_button)
        self.add(top)
        self.maximum = LineEdit()  # (a text field, as number() explains)
        self.maximum.setFixedWidth(110)
        self.maximum.setAlignment(Qt.AlignRight)
        self.maximum.setPlaceholderText(f"0–{instances.MOST}")
        self.maximum.setText(str(self.hub.farm_queue.limit))
        self.maximum.textChanged.connect(self._limit_changed)
        self.limit_card = Card(FIF.COMMAND_PROMPT, "Most emulators open at once",
                               "Farms past the limit wait their turn. 0: no limit.",
                               self.maximum, _muted(BodyLabel("0 = no limit")))
        self.add(self.limit_card)
        self.switching = SwitchButton()
        self.switching.setOnText("")
        self.switching.setOffText("")
        self.switching.setChecked(instances.switching())
        self.switching.checkedChanged.connect(self.hub.set_switching)
        self.switch_card = Card(FIF.SYNC, "Switch accounts when full",
                                "Once an account's storages are full, a farm whose emulator holds more accounts "
                                "(the game's Settings → Switch ID) plays the next one, until every one is full.",
                                self.switching)
        self.add(self.switch_card)
        self.rows: dict[int, FarmRow] = {}
        self.spares: list[SpareRow] = []
        self.accounts = AccountsPanel(self.hub, self)  # the farms, each with its accounts
        self.add(self.accounts)
        bar = QWidget()
        bar.setStyleSheet("background: transparent;")
        line = QHBoxLayout(bar)
        line.setContentsMargins(0, 0, 0, 0)
        line.setSpacing(8)
        self.add_button = PrimaryDropDownPushButton(FIF.ADD, "New instance")
        self.add_button.setToolTip("Make a new emulator instance, a copy of one with the game, and a farm for it")
        self.add_menu = RoundMenu(parent=self.add_button)
        self.add_button.setMenu(self.add_menu)
        line.addWidget(self.add_button)
        rescan = TransparentToolButton(FIF.SYNC)
        rescan.setToolTip("Look again for emulator instances (made in an emulator's own manager, say)")
        rescan.clicked.connect(lambda: self.hub.scan_emulators())
        line.addWidget(rescan)
        line.addStretch(1)
        self.add(bar)
        self.footer = tint(CaptionLabel(), MUTED)
        self.footer.setWordWrap(True)
        self.add(self.footer)
        self.layout_.addStretch(1)  # (room left over goes under it all, not between the title and the farms)
        self.picked: list[int] = instances.picked()
        self._choices: list = []
        self.timer = QTimer(self, interval=1000, timeout=self.tick)
        self.timer.start()

    def rebuild(self) -> None:
        """The farms there are, and the instances that could be farms."""
        for row in [*self.rows.values(), *self.spares]:
            row.hide()
            row.deleteLater()
        self.rows, self.spares = {}, []
        numbers = instances.numbers()
        self.picked = instances.picked()
        for n in numbers:
            self.rows[n] = FarmRow(self, n)  # placed in its account's group
        self._show_all()
        self._fill_choices(numbers)
        self.accounts.refresh()

    def _limit_changed(self, text: str) -> None:
        value = int(text) if text.isdecimal() and len(text) <= 2 else -1
        if not 0 <= value <= instances.MOST:
            self.limit_card.show_error(f"A whole number from 0 to {instances.MOST} (0: no limit)")
            return
        self.limit_card.show_error(None)
        try:
            instances.save_active_limit(value)
        except OSError as exc:
            log.warning("Couldn't save the farm limit: %s", exc)
        self.hub.farm_queue.set_limit(value)

    def _fill_choices(self, numbers: list[int]) -> None:
        """The instances no farm plays yet (a row each, after the farms), and
        New instance's menu: one per emulator."""
        devices = self.hub.farm_devices()
        # (an empty placeholder LDPlayer keeps, never started, isn't listed: it
        # has no game, and a new instance is a copy of a farm's anyway)
        self._choices = [c for c in self.hub.found if not c.empty
                         and not any(instances.same_instance(d, c.device(d)) for d in devices.values())]
        if len(numbers) < instances.MOST:
            from farmbot import portmap

            for choice in self._choices:
                # One whose port a farm's instance wants (MuMu's first and LDPlayer's
                # first are both on 5555) can't farm next to it: BlueStacks moves.
                clash = portmap.clash(choice.device(), devices, self.hub.found)
                if clash is not None and portmap.movable(choice.device(), devices[clash]):
                    clash = None
                self.spares.append(SpareRow(self, choice, clash))  # under "Other emulator instances"
        self.add_menu.clear()
        for emulator in self.hub.found_emulators:
            if emulator.mode == "bluestacks":
                text = "BlueStacks: in its Multi-Instance Manager…"
            else:
                source = instances.source_for(emulator, devices, self.hub.found)
                named = next((c for c in self.hub.found if c.mode == emulator.mode and c.install == emulator.install
                              and instances.same_instance(c.device(source), source)), None)
                text = (f"{emulator.name}: a copy of "
                        f"{_instance_name(named) if named else instances.describe(source)}")
            new = Action(FIF.COPY, text)
            new.setEnabled(not self.hub.creating)
            new.triggered.connect(lambda _=False, e=emulator: self.hub.create_farm(e))
            self.add_menu.addAction(new)
        room = len(numbers) < instances.MOST
        busy = self.hub.creating
        self.add_button.setEnabled(room and bool(self.hub.found_emulators))
        if busy:
            self.footer.setText(busy)
        elif not self.hub.found_emulators:
            self.footer.setText("No emulator found: install BlueStacks, LDPlayer or MuMu Player (Advanced → Emulator).")
        elif not room:
            self.footer.setText(f"COCFARM runs {instances.MOST} farms at most.")
        else:
            self.footer.setText("Farms can mix emulators. A new instance is a copy, signed in to the same account: "
                                "switch it to another account once (Supercell ID) and it stays on it. Each instance "
                                "needs about 2 CPU cores and 4 GB of memory.")

    def refresh(self) -> None:
        if self.switching.isChecked() != instances.switching():  # (switched in another farm's window)
            self.switching.blockSignals(True)
            self.switching.setChecked(instances.switching())
            self.switching.blockSignals(False)
        limit = str(self.hub.farm_queue.limit)
        if not self.maximum.hasFocus() and self.maximum.text() != limit:  # (set in another farm's window)
            self.maximum.blockSignals(True)
            self.maximum.setText(limit)
            self.maximum.blockSignals(False)
            self.limit_card.show_error(None)
        if list(self.rows) != instances.numbers():
            self.rebuild()
            return
        self.picked = instances.picked()
        for row in self.rows.values():
            row.refresh()
        self._show_all()
        self.accounts.refresh(force=False)

    def tick(self) -> None:
        if self.isVisible():
            self.refresh()
            self.hub.look_for_open()  # (every few seconds at most, on a worker thread)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    def farming(self) -> list[int]:
        """The farms farming (not those switching off)."""
        on = []
        for n in self.rows:
            window = self.hub.farm_window(n, create=False)
            if window is not None and window._running() and not window.switching_off():
                on.append(n)
        return on

    def _show_all(self) -> None:
        on, picked = len(self.farming()), len([n for n in self.picked if n in self.rows])
        queued = len(self.hub.farm_queue.waiting)
        if on:
            self.summary.setText(f"{on} farm{'s' * (on != 1)} farming" + (f" · {queued} queued" if queued else ""))
        else:
            self.summary.setText(f"{picked} of {len(self.rows)} farms picked" if len(self.rows) > 1 else "")
        self.all_button.setText("Stop" if on else "Start")
        self.all_button.setIcon(FIF.PAUSE if on else FIF.PLAY)
        self.all_button.setEnabled(bool(on or picked))
        self.all_button.setToolTip("Switch every farm off, each after its current step" if on else
                                   "Farm with every farm picked" if picked else "Pick a farm with its switch first")

    def _start_or_stop_all(self) -> None:
        on = self.farming()
        if on:
            for n in on:
                self.hub.farm_window(n).stop_soon()
        else:
            for n in self.picked:
                if n in self.rows:
                    self.hub.start_farm(n)
        self.refresh()

    def _add(self, choice: instances.Choice) -> None:
        self.hub.add_farm(choice.device())


def _instance_name(choice: instances.Choice) -> str:
    """An instance as its emulator's manager names it, e.g. "LDPlayer-1 (instance 1)"."""
    if choice.mode == "bluestacks":
        return choice.label
    number, _, name = choice.label.partition(": ")
    return f"{name or number} (instance {int(choice.key) + 1})"


class FarmbotWindow(FluentWindow):
    """A farm's window. Farm 1's is the hub, which keeps the others (made
    hidden, soon after COCFARM opens). One window at a time is COCFARM's main
    one: View on the Farms page puts another farm's window in its place.
    A farm can also be opened in a window of its own (``separate``):
    closing that one switches the farm off."""

    def __init__(self, config_path: str, serial: str | None = None, farm: int = 1,
                 hub: FarmbotWindow | None = None):
        super().__init__()
        # Windows 11's see-through Mica background is drawn again at every step
        # of a resize, which makes dragging the window's edge stutter.
        self.setMicaEffectEnabled(False)
        fill_behind(self)  # (and no white strip while it grows)
        self.farm, self.hub = farm, hub
        self.children: dict[int, FarmbotWindow] = {}  # the hub's: the other farms' windows
        self._closing = False
        self._names_read_again: set[str] = set()  # "Account 1" profiles whose name was read again
        self.full_accounts: set[str] = set()  # Switch accounts when full: the accounts found full this run
        self.separate = False  # opened in a window of its own, beside the main one
        self._left_until: datetime | None = None  # closed between upgrades until then
        self.main_view = 1  # the hub's: the farm in COCFARM's main window
        self.found: list[instances.Choice] = []  # the hub's: every emulator instance on this PC
        self.found_emulators: list[instances.Emulator] = []
        self.open_farms: set[int] = set()  # the hub's: the farms whose emulator instance is open (open_now)
        self._open_looking = False  # the hub's: a look for open instances is under way
        self._open_at: float | None = None  # the hub's: when the last look finished (monotonic)
        self.creating = ""  # the hub's: what Create new instance is doing
        self.last_input = time.monotonic()  # the hub's: when the mouse or keyboard was last used
        self._prebuilding = False  # the hub's: _prebuild has a turn coming
        self._build_overlay: splash.Overlay | None = None  # the hub's: shown while View builds a farm's window
        self._app_filter = False  # the hub's: its filter of every event in COCFARM is on
        self._stop_when_paused = False  # switched off: stops at the next safe point
        self._profile_cache: dict[int, tuple[float, ProfilesConfig]] = {}
        self.config_path = Path(config_path)
        if farm == 1:  # the other farms' folders are beside its file
            instances.ROOT = self.config_path.resolve().parent
        self.farm_queue = hub.farm_queue if hub is not None else instances.FarmQueue(instances.active_limit())
        if farm == 1 and not self.config_path.exists():
            self._offer_carry()  # (a new folder: maybe your farms are in the one you used before)
        # A new install (nothing of an earlier COCFARM here) gets the onboarding; an update never does.
        # Decided before ensure_config writes the settings file (see farmbot/onboarding.py).
        self.onboarding_due = farm == 1 and onboarding.start_if_new(self.config_path)
        self.onboarding_dialog = None
        self.first_run = ensure_config(self.config_path)
        if farm == 1:
            instances.mend_sizes()  # farms added before 0.9.10 had none of farm 1's button sizes
        if self.first_run:
            log.info("First run: created %s with the settings for BlueStacks at 860 x 672", self.config_path)
        self.profiles = accounts.Profiles.beside(self.config_path)
        self.config = accounts.load_active(self.config_path)  # with its profile's settings, if one is in use
        if self.first_run and self.onboarding_due and self.config.bot.language != i18n.current():
            # The language Windows is in (run_gui picked it): kept, so skipping the tour keeps it too.
            self.config.bot.language = i18n.current()
            save_config(self.config, self.config_path)
        self.tour_step = 0  # where the tour opens (past its language step once one was picked there)
        if serial:
            self.config.device.serial = serial
        if farm > 1:
            self.config.home = self.config_path.parent  # type: ignore[attr-defined] (its attack history and error screens)
        self.events: queue.Queue = queue.Queue()
        self.web_server = None  # the dashboard (farmbot/web.py), while it's on
        self.stop_event: threading.Event | None = None
        self.pause_event = threading.Event()  # Pause: the bot waits at its next safe point
        self.reread_switch_list = threading.Event()  # Read again (Farms page): its bot reads the Switch ID list
        # Read my army from the game (Army tab), the farm playing: the profiles that asked ("": the main
        # settings), shared with its bot, which reads My Army at that profile's next visit home.
        self.read_army: set[str] = set()
        # Each army file as last looked at (its time, its army): a newer army in it goes in attack.army.
        self._army_seen: dict[Path, tuple[int | None, Any]] = {}
        self._army_asked: set[Path] = set()  # army files of reads asked of the running bot, not in yet
        self._army_reading = False  # a read of the army while the farm is stopped, going on (Start waits)
        self.thread: threading.Thread | None = None
        self.bindings: dict[str, Binding] = {}
        self.cards: dict[str, Card] = {}
        self.dependents: list[tuple[str, list[Binding], Any]] = []
        # Settings shown only while another has a value (see shown_when): hidden, not greyed out.
        self.shown: list[tuple[str, list[str], Any]] = []
        # Share sliders: (path, the storage size it's a share of, its label, the resource's name)
        self.shares: list[tuple[str, str, QLabel, str]] = []
        self.has_errors = False
        self._loading = False
        self.session_start: float | None = None
        self.stats = {"bases": 0, "attacks": 0}
        self.run_from = 0  # attacks before this run: the Dashboard says how many it played
        self.stopped_by_you = False
        self.gained = {"gold": 0, "elixir": 0, "dark": 0}
        self.update_release = None  # a newer release on GitHub
        self.update_staged: Path | None = None  # downloaded and unpacked, ready to install
        self.update_busy = False
        self.update_bar: InfoBar | None = None

        # The version is in every bug report screenshot; the window's number, with several open.
        self.setWindowTitle(f"{APP_NAME} {__version__}" + (f" · Farm {farm}" if farm > 1 or len(instances.numbers()) > 1
                                                           else ""))
        self.setWindowIcon(QIcon(str(LOGO)))
        self._sharp_title_icon()
        self._title_bar_left()
        # Keep page names visible next to the icons (recognition over recall).
        self.navigationInterface.setExpandWidth(200)
        self.navigationInterface.setMinimumExpandWidth(900)
        self.resize(1320, 860)
        self.setMinimumSize(980, 640)
        # Theme first: set once every widget exists, it would restyle them all again (seconds).
        self._theme = None
        if hub is not None and hub._theme == self.config.bot.theme:  # set already: restyling every window takes seconds
            self._theme = hub._theme
        elif self.config.bot.theme in THEMES:
            self._apply_theme(self.config.bot.theme)
        self._build_title_bar()
        self.pages: dict[str, QWidget] = {}
        self.mirrors: dict[str, list[Binding]] = {}  # a setting shown on two pages
        self.mirror_cards: dict[str, list[Card]] = {}
        # Red badges on the side bar's pages and the tabs holding a setting with a mistake.
        self.error_badges: list[QWidget] = []
        self.error_places: list[tuple[str, str | None]] = []  # (page, tab) of each, shown
        self.first_error: Card | None = None
        self._syncing = False
        self.status_now = Status("ready", "")
        self.problem: Problem | None = None
        self.check_passed = False  # the emulator and game check passed this session
        self._found: dict[str, bool] = {}
        self.auto_village: str | None = None  # Auto switch: the village it moved on to this run
        self._verdict_kind = "wait"
        # Pages of settings only, built when first opened (or while nobody uses COCFARM): building
        # them all at once held a farm's window up for seconds. Until then their settings are
        # kept in ``_pending`` as the window would show them, so saving still has all of them.
        self._pending: dict[str, Any] = {}
        self._wired = False  # each setting's change is followed (and saved)
        self._lazy: dict[str, Callable[[], QWidget]] = {}  # page -> what builds it, until it's built
        self.fill_later: list[FoldCard] = []  # cards with insides made when first opened (see _unfilled)
        self._shells: dict[str, QWidget] = {}  # page -> what's in the side bar's stack for it
        self._page_order: list[str] = []
        self._add_page(self._home(), FIF.PIE_SINGLE, "Dashboard")
        self._lazy_page(self._home_village, "home_village", FIF.HOME, "Home village")
        self._lazy_page(self._builder_base, "builder_base", Glyph.HAMMER, "Builder base")
        self._lazy_page(self._wars_and_raids, "wars_and_raids", Glyph.SWORDS, "Wars & raids")
        self._lazy_page(self._when_to_play_page, "when_to_play", FIF.CALENDAR, "When to play")
        self._lazy_page(self._like_a_person_page, "like_a_person", FIF.FINGERPRINT, "Like a person")
        self._add_page(self._history(), FIF.HISTORY, "History")
        self.farms_page = FarmsPage(self)  # every farm, and every account's profile: opened by the account
        self.farms_page.setObjectName("profile")  # (bottom left), which shows as picked while it's open
        # As addSubInterface marks its pages: unmarked, every switch to or from it restyles the whole window.
        self.farms_page.setProperty("isStackedTransparent", False)
        self.stackedWidget.addWidget(self.farms_page)
        self.pages["Farms"] = self.farms_page
        self._page_order.append("Farms")
        self._add_page(self._advanced(), FIF.SETTING, "Advanced", NavigationItemPosition.BOTTOM)
        # This farm's account; a click lists the accounts (pick one to change its settings) and the
        # Farms page: every farm and every account.
        self.profile_nav = NavigationAvatarWidget("")
        self.navigationInterface.addWidget("profile", self.profile_nav, self._profile_menu,
                                           NavigationItemPosition.BOTTOM, tooltip="Accounts, farms")
        self._show_profiles()
        self._find_bluestacks()  # fills Advanced → Emulator
        self._dock_side_bar()
        self._build_aurora_dock()
        self.stackedWidget.setStyleSheet(_stacked_qss(isDarkTheme()))
        self.stackedWidget.currentChanged.connect(self._page_shown)  # (back and forth too, not only clicks)

        self.save_timer = QTimer(self, singleShot=True, interval=400, timeout=self._autosave)
        self._load()
        for binding in self.bindings.values():
            binding.connect(lambda *_: self._changed())
        self._wired = True  # (settings changed before this aren't saved: they're as loaded)
        self._changed(save=False)
        self._show_status(Status("ready", "Ready to farm", plan_summary(validate(self.collect())[0], lines=True)))

        self.log_handler = _QueueLogHandler(self.events, farm)
        logging.getLogger().addHandler(self.log_handler)
        logging.getLogger().setLevel(logging.INFO)
        self.poll_timer = QTimer(self, interval=100, timeout=self._poll)
        self.poll_timer.start()
        self.clock_timer = QTimer(self, interval=1000, timeout=self._tick)
        self.clock_timer.start()
        QShortcut(QKeySequence("F5"), self, activated=self.start)
        if farm == 1:  # the main window looks for updates and tells what's new, for every farm
            if self.onboarding_due:
                QTimer.singleShot(300, self, self.show_onboarding)
            self.update_timer = QTimer(self, interval=600_000, timeout=self._check_for_update)  # hourly at most
            self.update_timer.start()
            QTimer.singleShot(1500, lambda: splash.after(self._after_update))
            QTimer.singleShot(600, lambda: splash.after(self._whats_new))
            self._check_for_update()
            QTimer.singleShot(0, self, self._apply_web)
            self.scan_emulators()
            self.farms_page.rebuild()
            QTimer.singleShot(1500, lambda: splash.after(self._prebuild))  # the other farms' windows, so they show at once
        else:
            self.farms_page.rebuild()
        QShortcut(QKeySequence("Esc"), self, activated=self.stop)
        for i, name in enumerate(PAGES, start=1):
            QShortcut(QKeySequence(f"Ctrl+{i}"), self, activated=lambda n=name: self.show_page(n))
        qconfig.themeChanged.connect(self._theme_signal)
        if farm == 1:  # one filter for every farm's window: each event passes through all of them
            QApplication.instance().installEventFilter(self)  # Enter presses the focused button
            self._app_filter = True
        if self.LAZY_PAGES:
            QTimer.singleShot(1500, self, self._build_pages_idle)
        else:
            self.build_all_pages()

    _INPUT = (QEvent.KeyPress, QEvent.MouseButtonPress, QEvent.MouseMove, QEvent.Wheel)

    def eventFilter(self, obj, event) -> bool:
        kind = event.type()
        if kind in self._INPUT:
            self.last_input = time.monotonic()
            if (kind == QEvent.KeyPress and event.key() in (Qt.Key_Return, Qt.Key_Enter)
                    and obj is QApplication.focusWidget() and isinstance(obj, QAbstractButton) and obj.isEnabled()
                    and isinstance(obj.window(), FarmbotWindow)):
                obj.animateClick()
                return True
        return super().eventFilter(obj, event)

    # ------------------------------------------------------------ chrome
    TITLE_ICON = 28  # px; Fluent's own title bar icon is 18, too small for a detailed emblem

    def _title_bar_left(self) -> None:
        """No Back arrow (the pages aren't a history to go back through), and the
        title bar from the window's left edge, its logo leftmost."""
        back = self.navigationInterface.panel.returnButton
        room = back.sizePolicy()
        room.setRetainSizeWhenHidden(True)  # (its room kept: the menu button stays below the title bar)
        back.setSizePolicy(room)
        self.navigationInterface.setReturnButtonVisible(False)
        self.titleBar.hBoxLayout.setContentsMargins(14, 0, 0, 0)

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.titleBar.setGeometry(0, 0, self.width(), self.titleBar.height())  # (FluentWindow leaves 46 for Back)

    def _sharp_title_icon(self) -> None:
        """Draw the title bar logo larger, scaled smoothly at the screen's
        pixel density, so the emblem stays crisp."""
        label = getattr(self.titleBar, "iconLabel", None)
        if label is None:
            return
        ratio = self.devicePixelRatioF()
        side = round(self.TITLE_ICON * ratio)
        pixmap = QPixmap(str(LOGO)).scaled(side, side, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        pixmap.setDevicePixelRatio(ratio)
        label.setFixedSize(self.TITLE_ICON, self.TITLE_ICON)
        label.setPixmap(pixmap)

    def _build_title_bar(self) -> None:
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 12, 0)
        layout.setSpacing(10)
        self.state_chip = QLabel("Idle")
        self.state_chip.setAlignment(Qt.AlignCenter)
        self.state_chip.setMinimumWidth(84)
        self.state_chip.setMinimumHeight(24)
        self.status_label = CaptionLabel("")
        self.status_label.setMinimumWidth(220)
        self.save_label = CaptionLabel("")
        self.save_label.mousePressEvent = lambda _e: self._go_to_error()  # "Fix 1 setting": show it
        self.start_button = PrimaryPushButton(FIF.PLAY, "Start")
        self.start_button.setMinimumHeight(30)
        self.start_button.setToolTip("Start farming (F5)")
        self.start_button.clicked.connect(self.start)
        self.stop_button = PushButton(FIF.PAUSE, "Pause")
        self.stop_button.setMinimumHeight(30)
        self.stop_button.clicked.connect(self.stop)
        self._show_pause_button()
        self.stop_button.setEnabled(False)
        for w in (self.state_chip, self.status_label, self.save_label, self.start_button, self.stop_button):
            layout.addWidget(w)
        self.titleBar.hBoxLayout.insertWidget(3, bar, 0, Qt.AlignVCenter)

    def _add_page(self, page: QWidget, icon, text: str, position=NavigationItemPosition.TOP,
                  key: str | None = None) -> None:
        self._build_tick()
        self.pages[key or text] = page
        self._page_order.append(key or text)
        self._tabs_built_later(page)
        self.addSubInterface(page, icon, text, position)
        self._build_tick()

    def _build_tick(self) -> None:
        """While View waits for this window, or a page is built: the loading logo's next frame."""
        overlay = getattr(self.hub or self, "_build_overlay", None)
        if overlay is not None:
            overlay.tick()

    def _lazy_page(self, build: Callable[[], QWidget], route: str, icon, text: str,
                   position=NavigationItemPosition.TOP) -> None:
        """A page in the side bar, built (by ``build``) when first opened."""
        shell = QWidget()
        shell.setObjectName(route)  # the page's own name: the side bar finds it by that
        layout = QVBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        self._lazy[text] = build
        self._shells[text] = shell
        self._page_order.append(text)
        self.addSubInterface(shell, icon, text, position)

    def build_page(self, name: str, loading: bool = True) -> None:
        """Build the page ``name`` now, if it isn't yet, with its settings
        (``loading``: the logo breathes over the window meanwhile)."""
        build = self._lazy.get(name)
        if build is None:
            return
        hub = self.hub or self
        shell = self._shells[name]
        overlay = None
        if loading and self.isVisible() and hub._build_overlay is None:
            overlay = hub._build_overlay = splash.Overlay(self.stackedWidget, isDarkTheme())
            overlay.tick()
        try:
            with self._adopting():
                with self._building():
                    page = build()
                shell.layout().addWidget(page)
                self.pages[name] = page
                # In the side bar's order, as if it had been built with the window.
                self.pages = dict(sorted(self.pages.items(), key=lambda kv: self._page_order.index(kv[0])))
                self._tabs_built_later(page)
            self._lazy.pop(name, None)  # (only once built: a failed build is retried next time)
        finally:
            if overlay is not None:
                hub._build_overlay = None
                overlay.reveal()
        self._changed(save=False)  # its mistakes, greyed-out parts and the rest, as on every other page

    @contextlib.contextmanager
    def _adopting(self):
        """While a page or tab is made: its settings take the values kept for
        them, and are followed (and saved) from then on."""
        before = set(self.bindings)
        was_loading, self._loading = self._loading, True  # (nothing's saved half made)
        busy = not (self.hub or self).building_unseen  # (made while nobody waits for it: the mouse keeps its arrow)
        if busy:
            QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            yield
            new = [path for path in self.bindings if path not in before]
            for path in new:
                if path in self._pending:
                    self.bindings[path].set(self._pending[path])
            for path in new:  # (only once it shows them: until then saving takes the kept ones)
                self._pending.pop(path, None)
                self.bindings[path].connect(lambda *_: self._changed())
        finally:
            self._loading = was_loading
            if busy:
                QApplication.restoreOverrideCursor()

    def _tabs_built_later(self, page: QWidget) -> None:
        if isinstance(page, TabbedPage):
            page.builder = self._build_tab

    building_unseen = False  # (the hub's) making a page, tab or window nobody asked for yet

    @contextlib.contextmanager
    def _unseen(self):
        """While something is made ahead, unasked (the idle builders): no
        busy cursor, which would flicker every few hundred ms over the window."""
        was, self.building_unseen = self.building_unseen, True
        try:
            yield
        finally:
            self.building_unseen = was

    def _build_tab(self, make: Callable[[], None]) -> None:
        with self._adopting(), self._building():
            make()
        self._changed(save=False)

    def _unbuilt_tabs(self) -> list[tuple[TabbedPage, str]]:
        return [(page, key) for page in self.pages.values() if isinstance(page, TabbedPage) for key in page.unbuilt]

    @contextlib.contextmanager
    def _building(self):
        """While widgets are made: the hub's filter of every event is off
        (building sends tens of thousands, a fifth of the time)."""
        hub = self.hub or self
        quiet = hub._app_filter
        if quiet:
            QApplication.instance().removeEventFilter(hub)
            hub._app_filter = False
        try:
            yield
        finally:
            if quiet:
                QApplication.instance().installEventFilter(hub)
                hub._app_filter = True

    def build_all_pages(self) -> None:
        for name in list(self._lazy):
            self.build_page(name, loading=False)
        for page, key in self._unbuilt_tabs():
            page.build_tab(key)
        for card in self._unfilled():
            card.fill_now()

    def _unfilled(self) -> list[FoldCard]:
        """Cards whose insides are made when first opened, not opened yet."""
        self.fill_later = [c for c in self.fill_later if c.fill is not None]
        return self.fill_later

    def _idle_build(self) -> Callable[[], None] | None:
        """The next thing to make while nobody uses COCFARM: a page, a tab, then a card's insides."""
        if self._lazy:
            return lambda: self.build_page(next(iter(self._lazy)), loading=False)
        tabs = self._unbuilt_tabs()
        if tabs:
            page, key = tabs[0]
            return lambda: page.build_tab(key)
        cards = self._unfilled()
        return cards[0].fill_now if cards else None

    LAZY_PAGES = True  # False: every page built with the window (tests that look through them all)
    IDLE_BEFORE_PAGES = 3.0  # s without the mouse or keyboard
    BUILD_BREAK = 1.0  # s between two of them: a click then isn't likely to land while one's being made

    def _build_pages_idle(self) -> None:
        """Build the pages not opened yet one at a time, while nobody uses COCFARM."""
        if self._idle_build() is None or self._closing:
            return
        if self.hub is not None and not self.isVisible():
            # Another farm's window, hidden: its pages are built when it's
            # shown (each farm's pages take some 75 MB).
            QTimer.singleShot(5000, self, self._build_pages_idle)
            return
        hub = self.hub or self
        idle = time.monotonic() - hub.last_input
        if idle >= self.IDLE_BEFORE_PAGES and hub._build_overlay is None:
            with hub._unseen():
                self._idle_build()()
            # The next one after a short break. Each holds COCFARM up for a quarter of a second,
            # so back to back (they were 0.3 s apart) a click mostly landed in one: a lag spike.
            hub.last_input = time.monotonic() - self.IDLE_BEFORE_PAGES
            wait = int(self.BUILD_BREAK * 1000)
        else:
            wait = int(max(self.IDLE_BEFORE_PAGES - idle, 0) * 1000) + 100
        QTimer.singleShot(min(wait, 60_000), self, self._build_pages_idle)  # (looked at again within a minute: Qt's int)

    def _dock_side_bar(self) -> None:
        """The side bar open beside the pages, page names showing, as in every
        COCFARM window. Opened while the window was narrow (a farm's window
        is made hidden, before it has its place), it would float over the
        pages instead ("menu" mode) and stay that way."""
        panel = self.navigationInterface.panel
        if panel.displayMode == NavigationDisplayMode.EXPAND:
            return
        if panel.displayMode == NavigationDisplayMode.MENU:  # back into the window's side first
            panel.expandAni.setProperty("expand", False)
            panel._onExpandAniFinished()
            panel.resize(48, panel.height())
        if self.width() < self.minimumWidth():  # (not placed yet: the size it will have)
            self.resize(max(self.width(), 1160), self.height())
        panel.expand(useAni=False)

    def showEvent(self, event) -> None:
        # Only the floating state is put right: one collapsed with ≡ stays so.
        if self.navigationInterface.panel.displayMode == NavigationDisplayMode.MENU:
            self._dock_side_bar()
        super().showEvent(event)

    def _side_bar_like(self, other: FarmbotWindow) -> None:
        """Open or collapsed, as ``other``'s side bar (the window this one takes the place of)."""
        mine, theirs = self.navigationInterface.panel, other.navigationInterface.panel
        if theirs.displayMode == NavigationDisplayMode.EXPAND:
            self._dock_side_bar()
        elif mine.displayMode in (NavigationDisplayMode.EXPAND, NavigationDisplayMode.MENU):
            self._dock_side_bar()
            mine.collapse()

    def _normalBackgroundColor(self) -> QColor:
        return QColor("#080f1d" if isDarkTheme() else "#eaf1f8")

    def paintEvent(self, e) -> None:
        QWidget.paintEvent(self, e)
        _paint_aurora_backdrop(self)

    def _build_aurora_dock(self) -> None:
        """Floating frosted-glass top pill navigation bar (Option 2 Aurora OS style)."""
        wrap = QWidget()
        wrap.setStyleSheet("background: transparent;")
        wrap.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        outer = QHBoxLayout(wrap)
        outer.setContentsMargins(20, 4, 20, 2)
        dock = QFrame()
        dock.setObjectName("auroraDock")
        dock.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        row = QHBoxLayout(dock)
        row.setContentsMargins(10, 6, 10, 6)
        row.setSpacing(6)
        self.aurora_pills: dict[str, QPushButton] = {}
        row.addStretch(1)
        for name in PAGES:
            btn = QPushButton(tr(name))
            btn.setObjectName("auroraNavPill")
            btn.setCursor(Qt.PointingHandCursor)
            btn.setProperty("active", "true" if name == "Dashboard" else "false")
            btn.clicked.connect(lambda _=False, n=name: self.show_page(n))
            row.addWidget(btn)
            self.aurora_pills[name] = btn
        row.addStretch(1)
        self.aurora_dock_wrap = wrap
        self.aurora_dock = dock
        self.aurora_dock.setStyleSheet(_stacked_qss(isDarkTheme()))
        outer.addWidget(dock, 1)
        self.widgetLayout.removeWidget(self.stackedWidget)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(4)
        col.addWidget(wrap)
        col.addWidget(self.stackedWidget, 1)
        self.widgetLayout.addLayout(col, 1)

    def _page_shown(self, *_) -> None:
        current = self.stackedWidget.currentWidget()
        active_name = "Dashboard"
        for name, shell in {**self.pages, **self._shells}.items():
            if shell is current:
                active_name = name
                if name in self._lazy and shell is self._shells.get(name):
                    QTimer.singleShot(0, self, lambda n=name: self.build_page(n))  # after the switch is drawn
        for name, pill_btn in getattr(self, "aurora_pills", {}).items():
            want = "true" if name == active_name else "false"
            if pill_btn.property("active") != want:
                pill_btn.setProperty("active", want)
                pill_btn.style().unpolish(pill_btn)
                pill_btn.style().polish(pill_btn)

    def switchTo(self, interface: QWidget) -> None:
        for name, shell in self._shells.items():
            if shell is interface and name in self._lazy:
                self.build_page(name)
        super().switchTo(interface)

    def current_page(self) -> str:
        """The page showing in the window."""
        current = self.stackedWidget.currentWidget()
        return next((key for key, w in {**self.pages, **self._shells}.items() if w is current), "Dashboard")

    def show_page(self, name: str, tab: str | None = None) -> None:
        self.build_page(name)
        page = self.pages[name]
        if tab is not None:
            page.show_tab(tab)
        self.switchTo(self._shells.get(name, page))

    def _value(self, path: str) -> Any:
        """A setting as the window shows it (kept, if its page isn't built yet)."""
        return self.bindings[path].get() if path in self.bindings else self._pending.get(path)

    def _set_value(self, path: str, value: Any) -> None:
        """Show ``value`` for the setting ``path`` (kept for its page, if that isn't built yet)."""
        if path in self.bindings:
            self.bindings[path].set(value)
        elif path in self._pending:
            self._pending[path] = value
            if self._wired:  # (as a box's change would be: not while the window is still being made)
                self._changed()

    # ------------------------------------------------------------ helpers
    def _bind(self, path: str, binding: Binding) -> Binding:
        self.bindings[path] = binding
        return binding

    def _card(self, group: SettingCardGroup, path: str | None, icon, title: str, help_text: str,
              control: QWidget | None = None, *extra: QWidget) -> Card:
        self._build_tick()
        card = Card(icon, title, help_text, control, *extra)
        group.addSettingCard(card)
        if path:
            self.cards[path] = card
        return card

    def switch(self, group, path: str, icon, title: str, help_text: str = "") -> Card:
        w = SwitchButton()
        self._bind(path, bind_switch(w))
        return self._card(group, path, icon, title, help_text, w)

    def amount(self, group, path: str, icon, title: str, help_text: str = "") -> Card:
        w = LineEdit()
        w.setFixedWidth(170)
        w.setAlignment(Qt.AlignRight)
        w.setPlaceholderText("e.g. 1.5m")
        self._bind(path, bind_line(with_commas(w)))
        return self._card(group, path, icon, title, help_text, w)

    def number(self, group, path: str, icon, title: str, help_text: str = "", suffix: str = "") -> Card:
        # A text field rather than a spin box: Fluent's SpinBox draws an
        # empty box with current PySide6 releases. The range is checked by
        # the form, and shown as a placeholder.
        field = BY_PATH[path]
        w = LineEdit()
        w.setFixedWidth(110)
        w.setAlignment(Qt.AlignRight)
        w.setPlaceholderText(f"{field.low:g}–{field.high:g}")
        self._bind(path, bind_line(w))
        extra = [_muted(BodyLabel(suffix))] if suffix else []
        return self._card(group, path, icon, title, help_text, w, *extra)

    def number_range(self, group, low: str, high: str, icon, title: str, help_text: str = "",
                     suffix: str = "", joiner: str = "to") -> Card:
        """Two numbers on one row: ``title [low] to [high] suffix``."""
        edits = []
        for path in (low, high):
            field = BY_PATH[path]
            w = LineEdit()
            w.setFixedWidth(70)
            w.setAlignment(Qt.AlignRight)
            w.setPlaceholderText(f"{field.low:g}–{field.high:g}")
            self._bind(path, bind_line(w))
            edits.append(w)
        extra = [_muted(BodyLabel(joiner)), edits[1]] + ([_muted(BodyLabel(suffix))] if suffix else [])
        card = self._card(group, low, icon, title, help_text, edits[0], *extra)
        self.cards[high] = card
        return card

    def text(self, group, path: str, icon, title: str, help_text: str = "", width: int = 240) -> Card:
        w = LineEdit()
        w.setFixedWidth(width)
        self._bind(path, bind_line(w))
        return self._card(group, path, icon, title, help_text, w)

    def speed(self, group, path: str, icon, title: str, help_text: str) -> Card:
        slider = Slider(Qt.Horizontal)
        slider.setRange(1, 9)
        slider.setFixedWidth(220)
        value = StrongBodyLabel(str(slider.value()))  # setting it to 1 (its least) changes nothing, so no signal
        value.setFixedWidth(20)
        slider.valueChanged.connect(lambda v: value.setText(str(v)))
        slow, fast = _muted(CaptionLabel("Slow")), _muted(CaptionLabel("Fast"))
        _OffFader(slider, value, slow, fast)  # greyed out while what it depends on is off
        self._bind(path, Binding(slider.value, lambda v: slider.setValue(int(v)), slider.valueChanged.connect,
                                 [slider, value, slow, fast]))
        # The slider runs left to right in every language (Fluent's draws it so): its
        # words stay at their ends when the window is mirrored (Arabic, Persian).
        ends = QWidget()
        ends.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
        row = QHBoxLayout(ends)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        for w in (slow, slider, fast):
            row.addWidget(w)
        return self._card(group, path, icon, title, help_text, ends, value)

    def stars(self, group, path: str, icon, title: str, help_text: str) -> Card:
        """A 0-3 slider for a number of stars, with the number beside it."""
        slider = Slider(Qt.Horizontal)
        slider.setRange(0, 3)
        slider.setPageStep(1)
        slider.setFixedWidth(140)
        value = StrongBodyLabel("0 stars")  # (set to 0, its least, changes nothing: no signal)
        value.setFixedWidth(56)
        slider.valueChanged.connect(lambda v: value.setText("1 star" if v == 1 else f"{v} stars"))
        _OffFader(slider, value)  # greyed out while what it depends on is off
        self._bind(path, Binding(slider.value, lambda v: slider.setValue(int(v)), slider.valueChanged.connect,
                                 [slider, value]))
        return self._card(group, path, icon, title, help_text, slider, value)

    def share(self, group, path: str, icon, title: str, help_text: str, storage: str, noun: str) -> Card:
        """A 0-100% slider for a share of what a storage holds, with that
        amount beside it (``storage``: the path of the storage's size)."""
        slider = Slider(Qt.Horizontal)
        slider.setRange(0, 100)
        slider.setFixedWidth(160)
        amount = StrongBodyLabel("")
        amount.setFixedWidth(170)  # "70%  ·  14,700,000 elixir"
        _OffFader(slider, amount)  # greyed out while what it depends on is off
        self._bind(path, Binding(lambda: str(slider.value()), lambda v: slider.setValue(round(float(v))),
                                 slider.valueChanged.connect, [slider, amount]))
        self.shares.append((path, storage, amount, noun))
        return self._card(group, path, icon, title, help_text, slider, amount)

    def _show_shares(self, form: dict[str, Any]) -> None:
        for path, storage, label, noun in self.shares:
            share = int(form.get(path) or 0)
            try:
                most = parse_amount(form.get(storage, ""))
            except ValueError:
                most = 0
            label.setText(f"{share}%  ·  {round(share / 100 * most):,} {noun}" if most else
                          f"{share}%  ·  size not known yet")

    def _storage_group(self, page: Page, village: str) -> None:
        """What the storages hold: filled in by the bot, editable by hand
        (editing one turns reading it from the game off, so it's kept)."""
        prefix = "builder_" if village == "builder" else ""
        read = f"storage.{prefix}read"
        group = page.add(SettingCardGroup("Storages"))
        self.switch(group, read, FIF.SYNC, "Read from the game",
                    "Once a day it taps your loot (top right) to see what the storages hold. Off: it keeps the "
                    "amounts under What they hold.")
        kinds = {"gold": "Gold", "elixir": "Elixir"}
        if village == "home":
            kinds["dark"] = "Dark elixir"
        # The amounts: read by the bot, rarely typed by hand.
        amounts = MoreCard("What they hold", "As read from the game; type to correct one, or clear them all")
        paths = []
        for kind, name in kinds.items():
            path = f"storage.{prefix}{kind}"
            paths.append(path)
            self.amount(amounts, path, icons.icon(kind, 28), f"{name} storages hold",
                        "Wrong? Type the right amount (reading then turns off).")
            edit = self.bindings[path].widgets[0]
            edit.setPlaceholderText("not known yet")
            edit.textEdited.connect(lambda _, r=read: self.bindings[r].set(False))  # typed by you, not the bot

        def clear() -> None:
            for path in paths:
                self.bindings[path].set("")
            self.bindings[read].set(True)

        button = PushButton(FIF.DELETE, "Clear")
        button.clicked.connect(clear)
        self._card(amounts, None, FIF.BROOM, "Read them again",
                   "Clears the amounts so they're read again. Do it when you switch accounts.", button)
        _add_expanding(group, amounts)

    def segments(self, group, path: str, icon, title: str, help_text: str, keys: list[str] | dict[str, str],
                 width: int = 60) -> Card:
        w = SegmentedWidget()
        w.setFixedWidth(width * len(keys))
        self._bind(path, bind_segments(w, keys))
        return self._card(group, path, icon, title, help_text, w)

    def toggle_row(self, group, icon, title: str, help_text: str, paths: dict[str, str]) -> Card:
        """On/off settings side by side on one card: a toggle button each."""
        buttons = []
        for path, label in paths.items():
            b = toggle_button(label)
            b.setMinimumWidth(80)
            self._bind(path, Binding(b.isChecked, lambda v, b=b: b.setChecked(bool(v)), b.toggled.connect, [b]))
            buttons.append(b)
        card = self._card(group, None, icon, title, help_text, *buttons)
        for path in paths:
            self.cards[path] = card
        return card

    def priority(self, group, path: str, title: str, hint: str,
                 rows: dict[str, tuple[str, Any, str, tuple[str, ...]]],
                 mirrored: tuple[str, ...] = ()) -> PriorityList:
        """An ordered list (``path``) of things to switch on and off, each
        row: key -> (its switch's path, icon, title, resources it spends).
        ``mirrored``: rows whose switch is a setting with its own card
        elsewhere (the walls'), shown here too."""
        box = ListCard(title, hint)
        listing = PriorityList({k: (icon, name, spends) for k, (_, icon, name, spends) in rows.items()})
        box.column.addWidget(listing)
        self._bind(path, listing.binding())
        self.cards[path] = box
        for key, (switch_path, *_rest) in rows.items():
            if key in mirrored:
                self._mirror(switch_path, bind_switch(listing.switches[key]), box)
                continue
            self._bind(switch_path, bind_switch(listing.switches[key]))
            self.cards[switch_path] = box
        group.addSettingCard(box)
        return listing

    def shown_when(self, controller: str, *paths: str, when: Any = True) -> None:
        """Show the cards of ``paths`` only while ``controller`` is on (or,
        with ``when``, equals that value, or is one of a tuple of them; False:
        while it's off). For settings that mean nothing otherwise: hidden,
        the page is shorter than with them greyed out."""
        self.shown.append((controller, list(paths), when))
        self.depends(controller, *paths, when=when)

    def depends(self, controller: str, *paths: str, when: Any = True) -> None:
        """Enable the controls of ``paths`` only while ``controller`` is on
        (or, with ``when``, equals that value)."""
        self.dependents.append((controller, [self.bindings[p] for p in paths], when))

    def _template_note(self, *features: str) -> str:
        missing = [p.title for p in catalog.missing(self.library()) if p.feature in features]
        if not missing:
            return ""  # nothing to say
        return "Missing pictures (add them under Advanced → Pictures): " + ", ".join(missing)

    def library(self) -> TemplateLibrary:
        return TemplateLibrary(self.config.bot.templates)

    def _note(self, page: Page, text: str, colour: str = WARN) -> None:
        if not text:
            return
        card = SimpleCardWidget()
        layout = QHBoxLayout(card)
        layout.setContentsMargins(16, 12, 16, 12)
        label = BodyLabel(text)
        label.setWordWrap(True)
        tint(label, colour)
        layout.addWidget(label)
        page.add(card)

    # ------------------------------------------------------------ dashboard
    def _stat(self, title: str, colour: str | None = None, big: bool = True) -> tuple[ElevatedCardWidget, QLabel, QLabel]:
        card = ElevatedCardWidget()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(4)
        head = StrongBodyLabel(title)
        head.setWordWrap(True)
        if colour:
            tint(head, colour)
        value = tabular(TitleLabel("—") if big else SubtitleLabel("0"))
        note = _muted(CaptionLabel(""))
        note.setWordWrap(True)  # stat tiles share a row: wrap rather than widen the page
        for label in (head, value, note):
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        card.setMinimumWidth(120)
        layout.addWidget(head)
        layout.addWidget(value)
        layout.addWidget(note)
        return card, value, note

    @staticmethod
    def _divider(vertical: bool = False) -> QFrame:
        line = QFrame()
        if vertical:
            line.setFixedWidth(1)
        else:
            line.setFixedHeight(1)
        tint(line, None, lambda: f"background: {LINE}; border: none;")
        return line

    @staticmethod
    def _metric(title: str, colour: Any = None, value: str = "0") -> tuple[QWidget, QLabel, QLabel]:
        """A KPI number in a crisp subtle tile with an uppercase label and note."""
        box = QFrame()
        box.setObjectName("kpiTile")
        layout = QVBoxLayout(box)
        layout.setContentsMargins(12, 9, 12, 9)
        layout.setSpacing(2)
        head = _muted(CaptionLabel(title.upper()))
        if colour is not None:
            tint(head, colour)
        head.setFont(QFont(head.font().family(), 8, QFont.DemiBold))
        number = tabular(SubtitleLabel(value))
        note = _muted(CaptionLabel(""))
        for label in (head, number, note):
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            layout.addWidget(label)
        return box, number, note

    @staticmethod
    def _loot_figure(key: str, title: str) -> tuple[QWidget, QLabel, QLabel]:
        """An amount of one resource inside an elevated KPI tile with a coloured
        accent bar beside it: readable at a glance across the room."""
        box = QFrame()
        box.setObjectName("kpiTile")
        row = QHBoxLayout(box)
        row.setContentsMargins(14, 10, 14, 10)
        row.setSpacing(12)
        bar = QFrame()
        bar.setFixedWidth(4)
        tint(bar, None, lambda: f"background: {RESOURCE_COLOURS[key]}; border-radius: 2px;")
        row.addWidget(bar)
        column = QVBoxLayout()
        column.setSpacing(1)
        head = CaptionLabel(title)
        tint(head, RESOURCE_COLOURS[key], "font-weight: 600;")
        value = tabular(SubtitleLabel("—"))
        font = value.font()
        font.setPixelSize(28)
        font.setWeight(QFont.DemiBold)
        value.setFont(font)
        note = _muted(CaptionLabel(""))
        for label in (head, value, note):
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            column.addWidget(label)
        row.addLayout(column, 1)
        return box, value, note

    def _scout_card(self) -> ElevatedCardWidget:
        """The base on screen next to what it holds, and whether it's attacked."""
        card = ElevatedCardWidget()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(SubtitleLabel("Base being scouted"))
        header.addStretch(1)
        self.total_note = _muted(CaptionLabel(""))
        header.addWidget(self.total_note)
        header.addSpacing(8)
        self.verdict = QLabel("")
        self.verdict.setAlignment(Qt.AlignCenter)
        self.verdict.setMinimumWidth(130)
        self._verdict("wait")
        header.addWidget(self.verdict)
        layout.addLayout(header)

        self.scout_radar = ScoutRadarCanvas()
        layout.addWidget(self.scout_radar, 1)

        loot = QHBoxLayout()  # gold, elixir and dark elixir KPI tiles side by side
        loot.setSpacing(10)
        self.loot_value: dict[str, QLabel] = {}
        self.loot_note: dict[str, QLabel] = {}
        for key, name in RESOURCES:
            box, value, note = self._loot_figure(key, name)
            font = value.font()
            font.setPixelSize(20)
            value.setFont(font)
            loot.addWidget(box, 1)
            self.loot_value[key], self.loot_note[key] = value, note
        layout.addLayout(loot)
        return card

    def _upgrades_card(self) -> ElevatedCardWidget:
        """Builders: what each village's builders and laboratories have under
        way and the time left (from the village data), a column each, and
        B.O.B's four tasks under them while he's being unlocked. Hidden while
        the village data shows nothing of either."""
        card = ElevatedCardWidget()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 12, 18, 14)
        layout.setSpacing(10)
        header = QHBoxLayout()
        header.addWidget(SubtitleLabel("Builders"))
        header.addStretch(1)
        self.upgrades_read = _muted(CaptionLabel(""))
        header.addWidget(self.upgrades_read)
        layout.addLayout(header)
        self.upgrades_body = QVBoxLayout()
        self.upgrades_body.setSpacing(10)
        layout.addLayout(self.upgrades_body)
        self._upgrades_shown: tuple | None = None
        self.upgrades_timer = QTimer(self)
        self.upgrades_timer.timeout.connect(self._show_upgrades)
        self.upgrades_timer.start(60_000)  # (the times left)
        card.hide()
        return card

    # (a column's colour: builders in gold's, research in elixir's, pets their own)
    VILLAGE_DATA_OLD = 26 * 3600  # (the village data is read once a day while the bot runs)
    UPGRADE_COLOURS = {"builders": RESOURCE_COLOURS["gold"], "lab": RESOURCE_COLOURS["elixir"], "pets": PET}

    def _upgrade_group(self, group: Any) -> QWidget:
        """One village's builders, or one laboratory: a bar of its colour, its
        name (and how many builders are busy), then each upgrade with its time left.
        The Laboratory & Pet House: each name in its own colour, and the bar
        fading from the first to the second when both have something under way
        (the Laboratory's rows are listed first)."""
        colour = self.UPGRADE_COLOURS.get
        tones = [colour(s, RESOURCE_COLOURS["gold"]) for s in (group.parts or (group.slot,))]
        box = QFrame()
        box.setObjectName("upgradeTile")
        row = QHBoxLayout(box)
        row.setContentsMargins(12, 10, 12, 10)
        row.setSpacing(10)
        bar = QFrame()
        bar.setFixedWidth(4)
        if len(tones) > 1:
            tint(bar, None, lambda: "background: qlineargradient(x1:0, y1:0, x2:0, y2:1, "
                                    f"stop:0 {tones[0]}, stop:1 {tones[-1]}); border-radius: 2px;")
        else:
            tint(bar, None, lambda: f"background: {tones[0]}; border-radius: 2px;")
        row.addWidget(bar)
        column = QVBoxLayout()
        column.setSpacing(4)
        head = QHBoxLayout()
        head.setSpacing(0)
        names = group.title.split(" & ")
        slots = group.slots if len(group.slots) == len(names) else (group.slot,) * len(names)
        for n, (name, slot) in enumerate(zip(names, slots)):
            if n:
                head.addWidget(_muted(CaptionLabel("\u00a0&\u00a0")))
            title = CaptionLabel(name)
            tint(title, colour(slot, RESOURCE_COLOURS["gold"]), "font-weight: 600;")
            head.addWidget(title)
        head.addStretch(1)
        if group.busy:
            head.addWidget(pill(f"{group.busy[0]}/{group.busy[1]} busy", MUTED, SUBTLE))
        column.addLayout(head)
        for name, left in group.rows:
            line = QHBoxLayout()
            line.setSpacing(8)
            frac = _estimate_left_fraction(left)
            ring = AuroraRingGauge(colour(group.slot, RESOURCE_COLOURS["gold"]), "", diameter=30, stroke=3,
                                   fraction=frac, show_label=False)
            ring.set_value(f"{round(frac * 100)}%", frac)
            line.addWidget(ring, 0, Qt.AlignVCenter)
            label = BodyLabel(name)
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            label.setToolTip(name)
            line.addWidget(label, 1)
            line.addWidget(tabular(_muted(CaptionLabel(left))), 0, Qt.AlignRight | Qt.AlignVCenter)
            column.addLayout(line)
        if group.busy:
            free = group.busy[1] - group.busy[0]
            if free:
                column.addWidget(_muted(CaptionLabel(f"{free} free" if group.rows else "All free")))
        column.addStretch(1)
        row.addLayout(column, 1)
        return box

    def _bob_row(self, progress: Any) -> QWidget:
        """B.O.B, the home village's 6th builder, while he's being unlocked:
        how many of his four tasks are done, on a bar, then each task with how
        far it is (a tick once done; the game's wording when pointed at)."""
        from farmbot import bob

        box = QWidget()
        outer = QVBoxLayout(box)
        outer.setContentsMargins(0, 2, 0, 0)
        outer.setSpacing(8)
        top = QHBoxLayout()
        top.setSpacing(12)
        head = _muted(CaptionLabel("Unlock B.O.B (6th builder)"))
        head.setFont(QFont(head.font().family(), 8, QFont.DemiBold))
        top.addWidget(head)
        bar = ProgressBar()
        bar.setRange(0, 4)
        bar.setValue(progress.done)
        bar.setFixedWidth(110)
        top.addWidget(bar)
        top.addWidget(pill(f"{progress.done} of 4", GOOD if progress.done >= 4 else ACCENT, SUBTLE))
        top.addStretch(1)
        outer.addLayout(top)
        tasks_box = QWidget()
        tasks_flow = FlowLayout(tasks_box, needAni=False)
        tasks_flow.setContentsMargins(0, 0, 0, 0)
        tasks_flow.setHorizontalSpacing(14)
        tasks_flow.setVerticalSpacing(6)
        for name, have, need, tip in (
                ("Gear Ups", progress.gear_ups, bob.GEAR_UPS,
                 f"Do {bob.GEAR_UPS} Gear Ups in the home village (by hand: COCFARM doesn't)"),
                ("Best troop: level", progress.troop, bob.TROOP_LEVEL,
                 f"Upgrade any Builder Base troop to level {bob.TROOP_LEVEL}"),
                ("Best defense: level", progress.defense, bob.DEFENSE_LEVEL,
                 f"Upgrade any Builder Base defense to level {bob.DEFENSE_LEVEL}"),
                ("Heroes' levels", progress.heroes, bob.HERO_TOTAL,
                 f"Get the Builder Base heroes' levels to {bob.HERO_TOTAL} added up")):
            label = tabular(CaptionLabel(f"{name} {min(have, need)} of {need}"))
            label.setToolTip(tip)
            if have >= need:
                label.setText("\u2713 " + label.text())
                tint(label, GOOD, "font-weight: 600;")
            else:
                _muted(label)
            tasks_flow.addWidget(label)
        outer.addWidget(tasks_box)
        return box

    def _show_upgrades(self) -> None:
        from datetime import datetime

        from farmbot import bob, tracker

        if not hasattr(self, "upgrades_card"):
            return
        village = self.current_village()
        now = datetime.now().timestamp()
        groups = tracker.groups(village, now, idle=True)
        progress = bob.progress(village)
        shown = (tuple(groups), progress, village.timestamp if village else None)
        if shown == self._upgrades_shown:
            return
        self._upgrades_shown = shown
        while self.upgrades_body.count():
            item = self.upgrades_body.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        if groups:
            grid_box = QWidget()
            grid = QVBoxLayout(grid_box)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setSpacing(10)
            for group in groups:
                grid.addWidget(self._upgrade_group(group))
            self.upgrades_body.addWidget(grid_box)
        if progress is not None:
            if groups:
                self.upgrades_body.addWidget(self._divider())
            self.upgrades_body.addWidget(self._bob_row(progress))
        when = datetime.fromtimestamp(village.timestamp) if village and village.timestamp else None
        old = when is not None and now - village.timestamp > self.VILLAGE_DATA_OLD
        if when is None:
            self.upgrades_read.setText("")
        elif old:  # (read once a day while the bot runs: an older reading may show builders free that aren't)
            self.upgrades_read.setText(f"Village data from {when:%a %d %b}: start the bot to read it again")
        else:
            self.upgrades_read.setText(f"Village data from {when:%a %d %b, %H:%M}")
        tint(self.upgrades_read, WARN if old else MUTED)
        self.upgrades_card.setVisible(bool(groups) or progress is not None)

    def _session_card(self) -> ElevatedCardWidget:
        """Session Loot donut rings, stats, and last attack summary."""
        card = ElevatedCardWidget()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(SubtitleLabel("This session"))
        header.addStretch(1)
        self.town_hall_label = _muted(CaptionLabel(""))
        header.addWidget(self.town_hall_label)
        header.addSpacing(12)
        self.resources_label = _muted(CaptionLabel(""))
        header.addWidget(self.resources_label)
        live_tag = pill("LIVE", ACCENT, SUBTLE)
        header.addSpacing(8)
        header.addWidget(live_tag)
        layout.addLayout(header)

        # Glowing circular Session Loot rings (Option 2 Aurora center hero) + synced value/today labels.
        loot = QHBoxLayout()
        loot.setSpacing(10)
        self.gained_value: dict[str, QLabel] = {}
        self.gained_today: dict[str, QLabel] = {}
        self.gained_rings: dict[str, AuroraRingGauge] = {}
        scales = {"gold": 8_000_000.0, "elixir": 8_000_000.0, "dark": 80_000.0}
        for key, name in RESOURCES:
            col_box = QFrame()
            col_box.setObjectName("kpiTile")
            col_box.setToolTip(f"{name} gained this session (under it: today, from the attack history)")
            vb = QVBoxLayout(col_box)
            vb.setContentsMargins(8, 10, 8, 8)
            vb.setSpacing(4)
            ring = AuroraRingGauge(RESOURCE_COLOURS[key], f"{name.split()[0]} gained", diameter=96, stroke=8,
                                   fraction=0.12)
            vb.addWidget(ring, 0, Qt.AlignHCenter)
            val_proxy = _RingValueLabel(ring, scales[key], "0")
            vb.addWidget(val_proxy)
            note = _muted(CaptionLabel(""))
            note.setAlignment(Qt.AlignCenter)
            vb.addWidget(note)
            self.gained_rings[key] = ring
            self.gained_value[key], self.gained_today[key] = val_proxy, note
            loot.addWidget(col_box, 1)
        layout.addLayout(loot)

        row = QHBoxLayout()
        row.setSpacing(10)
        self.stat_value: dict[str, QLabel] = {}
        self.stat_note: dict[str, QLabel] = {}
        for key, name in (("bases", "Bases seen"), ("attacks", "Attacks"), ("runtime", "Running for")):
            box, value, note = self._metric(name)
            self.stat_value[key], self.stat_note[key] = value, note
            row.addWidget(box, 1)
        self.stat_value["runtime"].setText("—")
        layout.addLayout(row)
        self.gained_note = _muted(CaptionLabel(""))
        self.gained_note.setAlignment(Qt.AlignRight | Qt.AlignTop)
        self._show_today()

        layout.addWidget(self._divider())
        last = QHBoxLayout()
        last.setSpacing(12)
        head = _muted(CaptionLabel("LAST ATTACK"))
        head.setFont(QFont(head.font().family(), 8, QFont.DemiBold))
        last.addWidget(head, 0, Qt.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.last_attack = tabular(BodyLabel("None yet"))
        self.last_attack_note = _muted(CaptionLabel("What the base offered, how much was taken, and what you "
                                                    "gained."))
        for label in (self.last_attack, self.last_attack_note):
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            text.addWidget(label)
        last.addLayout(text, 1)
        last.addWidget(self.gained_note, 0, Qt.AlignTop)
        layout.addLayout(last)
        return card

    def _show_profiles(self) -> None:
        """The farm's account, at the bottom of the side bar (click: switch farms)."""
        active = self.config.profiles.active
        several = len(instances.numbers()) > 1
        self.profile_nav.setName(f"Farm {self.farm} · {active}" if several and active else
                                 active or (f"Farm {self.farm}" if several else "No account yet"))

    # ------------------------------------------------------------ farms (the main window's)
    def farm_window(self, n: int, create: bool = True) -> FarmbotWindow | None:
        """Farm ``n``'s window, made (hidden) when first needed with ``create``."""
        hub = self.hub or self
        if n == 1:
            return hub
        window = hub.children.get(n)
        if window is None and create:
            busy = not hub.building_unseen
            if busy:
                QApplication.setOverrideCursor(Qt.WaitCursor)  # a second or two: not built yet
            try:
                with hub._building():
                    window = FarmbotWindow(str(instances.config_path(n)), farm=n, hub=hub)
            finally:
                if busy:
                    QApplication.restoreOverrideCursor()
            hub.children[n] = window
        return window

    def farm_windows(self) -> dict[int, FarmbotWindow]:
        hub = self.hub or self
        return {1: hub, **hub.children}

    def farm_devices(self) -> dict[int, DeviceConfig]:
        """Each farm's emulator instance."""
        found = {}
        for n in instances.numbers():
            window = self.farm_window(n, create=False)
            try:
                found[n] = window.config.device if window is not None else instances.device_of(n)
            except (OSError, ValueError) as exc:
                log.warning("Farm %d's settings can't be read: %s", n, exc)
        return found

    IDLE_BEFORE_PREBUILD = 6.0  # s without the mouse or keyboard, COCFARM not the window in front
    IDLE_BEFORE_PREBUILD_IN_FRONT = 60.0  # s, while it is

    def _prebuild(self) -> None:
        """Make the farms' windows one by one while nobody uses COCFARM, so
        View and the own-window button show them at once. Building one holds
        COCFARM up for a second or two, so not while it's being used."""
        if self._prebuilding or self._closing:
            return
        if self._build_overlay is not None:  # View is building one now
            QTimer.singleShot(1000, self, self._prebuild)
            return
        missing = [n for n in instances.numbers() if n > 1 and n not in self.children]
        if not missing:
            return
        self._prebuilding = True
        idle = time.monotonic() - self.last_input
        # A second or more each, so while COCFARM is the window in front (someone reading a
        # page: a click then froze for a second) only after a long while untouched.
        need = self.IDLE_BEFORE_PREBUILD if QApplication.activeWindow() is None else self.IDLE_BEFORE_PREBUILD_IN_FRONT
        if idle >= need:
            with self._unseen():
                self.farm_window(missing[0])
            self.last_input = time.monotonic()  # the next one after as long untouched again
            wait = int(self.IDLE_BEFORE_PREBUILD * 1000)
        else:
            wait = min(int((need - idle) * 1000) + 100, 2000)  # (looked at again soon: COCFARM may go behind)
        QTimer.singleShot(wait, self, self._prebuild_again)

    def _prebuild_again(self) -> None:
        self._prebuilding = False
        self._prebuild()

    def scan_emulators(self, background: bool = True) -> None:
        """Every emulator instance on this PC. It asks the emulators' own
        tools (MuMu's can take a while), so not on the window's thread."""
        hub = self.hub or self

        def work() -> None:
            try:
                found_emulators, found = instances.emulators(), instances.choices()
            except Exception as exc:  # an emulator's own tool failed: say so rather than break the page
                log.warning("Couldn't list the emulators' instances: %s", exc)
                return
            if background:
                hub.events.put(("call", lambda: hub._scanned(found_emulators, found)))
            else:
                hub._scanned(found_emulators, found)

        if background:
            hub._spawn(work)
        else:
            work()

    def _scanned(self, found_emulators: list[instances.Emulator], found: list[instances.Choice]) -> None:
        self.found_emulators, self.found = found_emulators, found
        from farmbot import bluestacks

        # BlueStacks is moved off the other emulators' ports (it keeps the one
        # it's given), while another emulator is installed.
        others = any(e.mode != "bluestacks" for e in found_emulators)
        bluestacks.other_ports = (lambda cfg, listed=found: instances.other_ports(cfg, listed)) if others else None
        self.rebuild_farm_pages()
        if self.onboarding_dialog is not None:  # its list of instances
            self.onboarding_dialog.refresh()

    def look_for_open(self) -> None:
        """Which farms' emulator instances are open on this PC (each
        emulator's own tool is asked: a worker thread's job), every
        open_now.EVERY seconds at most. Nothing is started or stopped."""
        hub = self.hub or self
        if hub._open_looking or (hub._open_at is not None and time.monotonic() - hub._open_at < open_now.EVERY):
            return
        hub._open_looking = True

        def work() -> None:
            try:
                found = open_now.open_choices()
            except Exception as exc:
                log.debug("Couldn't tell which emulator instances are open: %s", exc)
                found = None
            hub.events.put(("call", lambda: hub._looked_for_open(found)))

        hub._spawn(work)

    def _looked_for_open(self, found: list[instances.Choice] | None) -> None:
        self._open_looking, self._open_at = False, time.monotonic()
        if found is None:
            return
        farms = open_now.open_farms(self.farm_devices(), found)
        if farms != self.open_farms:
            self.open_farms = farms
            self.refresh_farm_pages()

    def rebuild_farm_pages(self) -> None:
        for window in self.farm_windows().values():
            window.farms_page.rebuild()
        self._retitle()

    def refresh_farm_pages(self) -> None:
        for window in self.farm_windows().values():
            window.farms_page.refresh()

    def _retitle(self) -> None:
        several = len(instances.numbers()) > 1
        for n, window in self.farm_windows().items():
            window.setWindowTitle(f"{APP_NAME} {__version__}" + (f" · Farm {n}" if several or n > 1 else ""))

    def view_farm(self, n: int, here: FarmbotWindow | None = None) -> None:
        """Show farm ``n`` in COCFARM's main window: its window takes the
        place of the one showing there, on the same page."""
        hub = self.hub or self
        main = hub.farm_window(hub.main_view, create=False) or hub
        place = main if main.isVisible() else (here or main)
        page = place.current_page()
        loading = None
        built = hub.farm_window(n, create=False)
        if (built is None or page in built._lazy) and built is not place and place.isVisible():
            # Its window or this page of it not built yet: the logo breathes over this window meanwhile.
            loading = hub._build_overlay = splash.Overlay(place, isDarkTheme(), f"Loading farm {n}…")
            loading.tick()
        target = None
        try:
            target = hub.farm_window(n)
            if target is not place:
                target.build_page(page, loading=False)
        finally:
            hub._build_overlay = None
            if loading is not None and target is place:
                loading.reveal()  # (also when the build failed: never leave the cover up)
        if target is place:
            return
        maximized = place.isMaximized()
        target.separate = False
        target.setGeometry(place.geometry())
        target._side_bar_like(place)
        if loading is not None:  # loaded: the logo grows away on the new window, showing it
            reveal = splash.Overlay(target, isDarkTheme(), scale=loading.scale())
            loading.deleteLater()
            QTimer.singleShot(0, reveal, reveal.reveal)
        target.show_page(page)
        target.showMaximized() if maximized else target.showNormal()
        target.raise_()
        target.activateWindow()
        if not place.separate:
            place.hide()
        hub.main_view = n
        hub.refresh_farm_pages()

    def open_separately(self, n: int) -> None:
        """Farm ``n`` in a window of its own, beside the main one."""
        hub = self.hub or self
        if n == hub.main_view:
            return
        window = hub.farm_window(n)
        if not window.isVisible():
            main = hub.farm_window(hub.main_view, create=False) or hub
            window.separate = True
            window.setGeometry(main.geometry().translated(40, 40))
            window.showNormal()
        window.raise_()
        window.activateWindow()
        hub.refresh_farm_pages()

    def add_farm(self, device: DeviceConfig, quiet: bool = False, account: str = "") -> int | None:
        """A farm for this emulator instance, with the last farm's settings;
        ``account``: the profile it plays, when known."""
        hub = self.hub or self
        source = instances.numbers()[-1]
        window = hub.farm_window(source, create=False)
        if window is not None:
            window._flush_save()  # the new farm starts from its settings
        others = hub.farm_devices()
        try:
            n = instances.add(device, source, account=account)
        except (OSError, ValueError) as exc:
            notice(InfoBarIcon.ERROR, "Couldn't add it", str(exc), duration=6000, parent=self._shown())
            return None
        hub.rebuild_farm_pages()
        clash = instances.port_clash(device, others, hub.found)
        from farmbot import portmap

        if clash is not None and portmap.movable(device, others[clash]):
            notice(InfoBarIcon.INFORMATION, f"Added farm {n}", f"Its instance has the same connection port as farm "
                   f"{clash}'s. BlueStacks keeps whatever port it's given, so COCFARM gives it another one when it "
                   "starts: both can farm at the same time.", duration=10000, parent=self._shown())
        elif clash is not None and "ldplayer" in (device.mode, others[clash].mode):
            notice(InfoBarIcon.INFORMATION, f"Added farm {n}", f"Its instance has the same connection port "
                   f"as farm {clash}'s. When both farm, COCFARM copies the LDPlayer one (with the game and its login) "
                   "to an instance with a port of its own: that takes a few minutes and several GB of disk, and the "
                   "old instance can be deleted after.", duration=12000, parent=self._shown())
        elif clash is not None:
            notice(InfoBarIcon.WARNING, f"Added farm {n}, but…", f"Its emulator instance has the same connection "
                   f"port as farm {clash}'s, so the two can't play at the same time. Give one of them another "
                   "instance (or another port in the emulator's settings).", duration=12000, parent=self._shown())
        elif not quiet:
            notice(InfoBarIcon.SUCCESS, f"Added farm {n}", "It's picked: Start farms it.", duration=5000,
                   parent=self._shown())
        QTimer.singleShot(500, hub, hub._prebuild)
        return n

    def _shown(self) -> FarmbotWindow:
        """The window to tell things in: COCFARM's main one."""
        hub = self.hub or self
        main = hub.farm_window(hub.main_view, create=False)
        return main if main is not None and main.isVisible() else self

    def create_farm(self, emulator: instances.Emulator, close: bool = False) -> None:
        """Create new instance: a copy of one of ``emulator``'s instances (the
        last farm's on it, with the game set up), and a farm for it."""
        hub = self.hub or self
        if emulator.mode == "bluestacks":
            hub._create_in_bluestacks()
            return
        devices = hub.farm_devices()
        device = instances.source_for(emulator, devices, hub.found)
        playing = next((n for n, d in devices.items() if instances.same_instance(d, device) and hub.farm_running(n)),
                       None)
        if playing is not None:
            notice(InfoBarIcon.WARNING, f"Switch farm {playing} off first", "Its emulator instance is the one "
                   "copied, and a running one can't be.", duration=6000, parent=self._shown())
            return
        copied = next((n for n, d in devices.items() if instances.same_instance(d, device)), None)
        account = hub.farm_profile(copied) if copied is not None else ""
        if account not in hub.profiles.names():
            account = ""
        hub.creating = f"Copying {instances.describe(device)}… copying the game takes a minute or two."
        hub.rebuild_farm_pages()
        events = hub.events

        # A new LDPlayer instance never gets a number whose port another farm's
        # instance wants, nor one another LDPlayer has (one numbering for both).
        from farmbot import ldplayer, portmap

        avoid: set[int] = set()
        if device.mode == "ldplayer":
            picked = ldplayer.pick_install(device, ldplayer.find_installs())  # ("": the newest found)
            avoid = portmap.ldplayer_avoid(picked.name if picked else device.ldplayer, devices.values(), hub.found)

        def work() -> None:
            try:
                key = instances.create_instance(device, close=close, avoid=avoid)
            except instances.StillOpen as exc:
                events.put(("call", lambda name=str(exc): hub._created(emulator, None, still_open=name)))
            except Exception as exc:
                events.put(("call", lambda message=str(exc): hub._created(emulator, None, error=message)))
            else:
                made = copy.deepcopy(device)
                instances.set_key(made, key)
                events.put(("call", lambda: hub._created(emulator, made, account=account)))

        hub._spawn(work)

    def _created(self, emulator: instances.Emulator, device: DeviceConfig | None, still_open: str = "",
                 error: str = "", account: str = "") -> None:
        self.creating = ""
        self.scan_emulators()  # the new instance
        self.rebuild_farm_pages()
        shown = self._shown()
        if still_open:
            box = Confirm(f"Close {still_open} to copy it?", "A running emulator instance can't be copied. COCFARM "
                          "closes it, makes the copy, and it can be opened again after.", shown)
            box.yesButton.setText("Close and copy")
            if box.exec():
                self.create_farm(emulator, close=True)
            return
        if error:
            notice(InfoBarIcon.ERROR, "Couldn't make the instance", error, duration=8000, parent=shown)
            return
        n = self.add_farm(device, account=account)
        if n is not None:
            where = f"{account}'s account, so it's listed under {account}" if account else "the same account"
            notice(InfoBarIcon.SUCCESS, f"Made farm {n}'s instance", f"It's a copy, signed in to {where}. To farm "
                   "another account with it, open it once and sign in to that account with Supercell ID: the farm "
                   "moves to that account's group when it sees the new name.", duration=15000, parent=shown)

    def delete_instance(self, choice: instances.Choice, close: bool = False) -> None:
        """Delete an emulator instance no farm plays, after asking."""
        hub = self.hub or self
        shown = hub._shown()
        name = f"{choice.emulator}'s {_instance_name(choice)}"
        if not close:
            box = Confirm(f"Delete {name}?", "The emulator instance is deleted, with everything in it: the game "
                          "and its files. It can't be undone. The Clash of Clans account itself is safe (it's kept "
                          "by Supercell, not in the emulator).", shown)
            box.yesButton.setText("Delete")
            if not box.exec():
                return
        device = choice.device()
        events = hub.events

        def work() -> None:
            try:
                instances.delete_instance(device, close=close)
            except instances.StillOpen:
                events.put(("call", lambda: hub._deleted(choice, still_open=True)))
            except Exception as exc:
                events.put(("call", lambda message=str(exc): hub._deleted(choice, error=message)))
            else:
                events.put(("call", lambda: hub._deleted(choice)))

        hub._spawn(work)

    def _deleted(self, choice: instances.Choice, still_open: bool = False, error: str = "") -> None:
        shown = self._shown()
        if still_open:
            box = Confirm(f"Close {_instance_name(choice)} to delete it?", "It's open in the emulator. COCFARM "
                          "closes it, then deletes it.", shown)
            box.yesButton.setText("Close and delete")
            if box.exec():
                self.delete_instance(choice, close=True)
            return
        if error:
            notice(InfoBarIcon.ERROR, "Couldn't delete it", error, duration=8000, parent=shown)
        else:
            notice(InfoBarIcon.SUCCESS, "Deleted", f"{choice.emulator}'s {_instance_name(choice)} is gone.",
                   duration=5000, parent=shown)
        self.scan_emulators()

    def open_bluestacks_manager(self) -> bool:
        import subprocess

        manager = instances.bluestacks_manager()
        try:
            if manager is None:
                raise OSError("it wasn't found in the BlueStacks folder")
            subprocess.Popen([str(manager)])
            return True
        except OSError as exc:
            notice(InfoBarIcon.ERROR, "Couldn't open BlueStacks' Multi-Instance Manager", str(exc), duration=6000,
                   parent=self._shown())
            return False

    def _create_in_bluestacks(self) -> None:
        """BlueStacks makes instances only in its Multi-Instance Manager: open
        it, and add a farm for the instance made there once it shows up."""
        import subprocess

        manager = instances.bluestacks_manager()
        if manager is None:
            notice(InfoBarIcon.ERROR, "BlueStacks' Multi-Instance Manager wasn't found",
                   "Open it from the BlueStacks folder, make an instance, then press the refresh button here.",
                   duration=8000, parent=self._shown())
            return
        before = {c.key for c in instances.choices(DeviceConfig(mode="bluestacks"))}
        try:
            subprocess.Popen([str(manager)])
        except OSError as exc:
            notice(InfoBarIcon.ERROR, "Couldn't open it", str(exc), duration=6000, parent=self._shown())
            return
        self.creating = ("Waiting for the new BlueStacks instance: in the Multi-Instance Manager, press Instance, "
                         "then Clone, and clone the instance with the game.")
        self.rebuild_farm_pages()
        tries = {"left": 200}  # 10 minutes

        def look() -> None:
            tries["left"] -= 1
            made = [c for c in instances.choices(DeviceConfig(mode="bluestacks")) if c.key not in before]
            if made or tries["left"] <= 0:
                timer.stop()
                self.creating = ""
                self.scan_emulators()
                self.rebuild_farm_pages()
                if made:
                    self.add_farm(made[0].device())

        timer = QTimer(self, interval=3000, timeout=look)
        timer.start()

    def farm_running(self, n: int) -> bool:
        window = self.farm_window(n, create=False)
        return window is not None and window._running()

    def farm_profile(self, n: int) -> str:
        """The profile farm ``n`` plays with ("": none yet)."""
        return self.farm_accounts(n).active

    def farm_accounts(self, n: int) -> ProfilesConfig:
        """Farm ``n``'s accounts: the profile it plays with, whether it
        switches accounts when full, and its Switch ID list as last seen."""
        window = self.farm_window(n, create=False)
        if window is not None:
            return window.config.profiles
        path = instances.config_path(n)
        try:
            stamp = path.stat().st_mtime
            cached = self._profile_cache.get(n)
            if cached is None or cached[0] != stamp:
                cached = (stamp, load_config(path).profiles)
                self._profile_cache[n] = cached
            return cached[1]
        except (OSError, ValueError):
            return ProfilesConfig()

    def read_switch_list_again(self, n: int) -> None:
        """Read again (Farms page): farm ``n``'s saved Switch ID list is
        forgotten, and (running) its bot reads the list at its next Home; else
        it's read the next time the farm starts."""
        self.edit_farm(n, lambda config: config.profiles.switch_list.clear())
        window = self.farm_window(n, create=False)
        if window is not None and window._running():
            window.reread_switch_list.set()
        self.refresh_farm_pages()

    def set_switching(self, on: bool) -> None:
        """Switch accounts when full, for every farm (Farms page): running
        farms do from their next full storage."""
        try:
            instances.save_switching(on)
        except OSError as exc:
            log.warning("Couldn't save Switch accounts when full: %s", exc)
        self.refresh_farm_pages()

    def farms_using(self, name: str) -> list[int]:
        return [n for n in instances.numbers() if name and self.farm_profile(n) == name]

    def edit_farm(self, n: int, change: Callable[[Config], Any]) -> None:
        """Change farm ``n``'s settings file (its window's settings, if it has one)."""
        window = self.farm_window(n, create=False)
        if window is not None:
            window._flush_save()
            change(window.config)
            accounts.save_active(window.config, window.config_path)
            window._show_profiles()
            return
        path = instances.config_path(n)
        config = load_config(path)
        change(config)
        save_config(config, path)

    def start_farm(self, n: int) -> None:
        window = self.farm_window(n)
        window.start(show=False)
        if not window._running() and not window.isVisible():  # it says why in its own window
            self.view_farm(n)

    def remove_farm(self, n: int) -> None:
        hub = self.hub or self
        # Its folder first: if that can't go, the farm (and its window) stay as they were.
        try:
            instances.remove(n)
        except (OSError, ValueError) as exc:
            notice(InfoBarIcon.ERROR, "Couldn't remove it", str(exc), duration=6000, parent=hub)
            hub.rebuild_farm_pages()
            return
        window = hub.children.pop(n, None)
        if window is not None:
            window.stop_now()
            window._closing = True
            window.close()
            window.deleteLater()
        if hub.main_view == n:
            hub.main_view = 1
            hub.showNormal()
        hub.rebuild_farm_pages()

    def _spawn(self, target: Callable, *args) -> threading.Thread:
        """A worker thread, its log lines marked as this window's farm's."""
        def run() -> None:
            instances.mark(self.farm)
            target(*args)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def _flush_save(self) -> None:
        """Save edits still waiting to be (they belong to the profile in use)."""
        if self.save_timer.isActive():
            self.save_timer.stop()
            self._autosave()

    def _use_profile(self, name: str) -> None:
        """Put profile ``name``'s settings ("": the main file's) in place:
        the running bot holds the same Config, so it plays with them too."""
        self._flush_save()  # the last edits belong to the profile being left
        main = load_config(self.config_path)
        source = self.profiles.load(name, main) if name else main
        before = copy.deepcopy(self.config)
        try:
            accounts.take(source, self.config)
            self.config.profiles.active = name
            accounts.save_active(self.config, self.config_path)
        except (OSError, ValueError):
            # The live config had switched already: put it back, or the next
            # save would write the old profile's values over the new one's.
            for f in dataclasses.fields(self.config):
                setattr(self.config, f.name, getattr(before, f.name))
            raise
        self._load()
        self._changed(save=False)
        self._show_profiles()

    def _profile_menu(self) -> None:
        """The side bar's account: every account's profile, to see and change
        its settings here without starting the farm (picked while it's
        stopped: a farm playing uses the account the game shows), and Farms."""
        hub = self.hub or self
        QTimer.singleShot(0, self, self._unpick_profile_nav)  # (only the page shown is picked in the side bar)
        names = self.profiles.names()
        running = self._running()
        active = self.config.profiles.active
        menu = RoundMenu(parent=self)
        for name in names:
            farm = None if name == active else next((n for n in hub.farms_using(name) if n != self.farm), None)
            action = Action(FIF.ACCEPT if name == active else FIF.PEOPLE,
                            f"{name} (farm {farm})" if farm else name)
            if farm:  # its settings are that farm's: shown there
                action.triggered.connect(lambda _=False, f=farm: hub.view_farm(f, self))
            else:
                action.setEnabled(not running and name != active)
                action.triggered.connect(lambda _=False, n=name: self._pick_profile(n))
            menu.addAction(action)
        if not names:
            none = Action(FIF.PEOPLE, "No accounts yet: made when the bot sees one in the game")
            none.setEnabled(False)
            menu.addAction(none)
        elif running:
            hint = Action(FIF.INFO, "Stop the farm to change another account's settings")
            hint.setEnabled(False)
            menu.addAction(hint)
        menu.addSeparator()
        farms = Action(FIF.APPLICATION, "Farms and accounts")
        farms.triggered.connect(lambda _=False: self.show_page("Farms"))
        menu.addAction(farms)
        nav = self.profile_nav
        menu.exec(nav.mapToGlobal(nav.rect().topRight()), aniType=MenuAnimationType.PULL_UP)

    def _unpick_profile_nav(self) -> None:
        page = self.stackedWidget.currentWidget()
        if page is not None and page.objectName():
            self.navigationInterface.setCurrentItem(page.objectName())

    def _pick_profile(self, name: str) -> None:
        """Show (and change) profile ``name``'s settings. Starting the farm
        still puts in place the profile of the account the game shows."""
        if self._running() or name == self.config.profiles.active:
            return
        self._use_profile(name)
        (self.hub or self).refresh_farm_pages()
        notice(InfoBarIcon.SUCCESS, f"{name}'s settings", "Changes now go to this account. When the farm "
               "starts, the bot uses the settings of the account the game shows.", duration=6000, parent=self)

    def _switch_list_seen(self, names: list[str], whole: bool = False, full: set[str] | None = None) -> None:
        """The bot read this farm's Switch ID list: kept (the Farms page lists
        them under the farm), in the list's order. Read ``whole``: it
        replaces the one kept; else the ones seen now come first, the rest
        (further down, not scrolled to) after. ``full``: this run's full
        accounts (marked on the page)."""
        from farmbot.tasks.switch_account import simple

        if full is not None and full != self.full_accounts:
            self.full_accounts = set(full)
            (self.hub or self).refresh_farm_pages()
        old = self.config.profiles.switch_list
        now = {simple(n) for n in names}
        merged = list(names) if whole else [*names, *(n for n in old if simple(n) not in now)]
        if merged == old:
            return
        self._flush_save()
        self.config.profiles.switch_list = merged
        accounts.save_active(self.config, self.config_path)
        (self.hub or self).refresh_farm_pages()

    def _account_from_bot(self, mask: np.ndarray, picture: np.ndarray | None = None) -> str | None:
        """Bot thread: the profile for the account with this name (switched
        to on the window's thread, which owns the settings)."""
        box: dict[str, str | None] = {}
        done = threading.Event()
        self.events.put(("account", (mask, box, done, picture)))
        while not done.wait(ACCOUNT_POLL):
            if self.stop_event is None or self.stop_event.is_set():
                return None
        return box.get("name")

    def _rename_profile(self, old: str, new: str) -> str | None:
        """Rename profile ``old`` to ``new`` in every farm's settings that
        use it. The new name, or None if it couldn't be renamed."""
        hub = self.hub or self
        for window in hub.farm_windows().values():
            window._flush_save()
        try:
            new = self.profiles.rename(old, new)
        except (OSError, ValueError) as exc:
            log.info("Couldn't rename profile %s to %s: %s", old, new, exc)
            return None
        _history_kept(lambda file: snapshots.rename(file, old, new), self.config_path)

        def renamed(config: Config) -> None:
            if config.profiles.active == old:
                config.profiles.active = new
            if config.profiles.default == old:
                config.profiles.default = new

        for n in instances.numbers():
            hub.edit_farm(n, renamed)
        hub.rebuild_farm_pages()
        log.info("Renamed profile %s to %s (the account's name)", old, new)
        notice(InfoBarIcon.SUCCESS, "Account named", f"{old} is now {new}, after the account's name.",
               duration=6000, parent=self)
        return new

    def _account_seen(self, mask: np.ndarray, picture: np.ndarray | None = None) -> str | None:
        if self.save_timer.isActive():
            self.save_timer.stop()
            self._autosave()
        try:
            namer = accounts.namer_for(picture)
            name, made = accounts.for_account(self.profiles, self.config, mask, namer)
        except (OSError, ValueError) as exc:
            log.warning("Couldn't pick a profile: %s", exc)
            return None
        if name is None:
            return None
        if not made and name not in self._names_read_again:
            # Made while its name couldn't be read ("Account 1"): read again,
            # once a session, and named after the account if that works.
            self._names_read_again.add(name)
            new = accounts.read_later(self.profiles, name, mask, namer)
            if new is not None:
                name = self._rename_profile(name, new) or name
        if made:
            starred = self.config.profiles.default
            known = starred and self.profiles.path(starred).is_file()
            source = f"{starred}'s settings" if known else "the settings in use"
            notice(InfoBarIcon.SUCCESS, "New account", f"Made the profile {name} for it, from {source}. "
                   "Manage accounts on the Farms page.", duration=8000,
                   parent=self)
        if name != self.config.profiles.active:
            self._use_profile(name)
        else:
            self._show_profiles()
        return name

    def _home(self) -> Page:
        page = Page("home", "Dashboard", "What COCFARM is doing right now, and what it has earned.")
        self.status_card = page.add(self._status_panel())

        farm = self.farm_group = page.add(SettingCardGroup("What to farm"))
        self.segments(farm, "bot.mode", FIF.HOME, "Village",
                      "Its settings are on the page of the same name. Auto switch: one village until its "
                      "storages are full, then the other.",
                      {"home": "Home village", "builder": "Builder base", "auto": "Auto switch"}, width=120)
        self.segments(farm, "bot.auto_first", FIF.PIN, "Start with",
                      "The village Auto switch farms first. It stops once both villages' storages (picked on "
                      "When to play) are full.",
                      {"home": "Home village", "builder": "Builder base"}, width=130)
        self.depends("bot.mode", "bot.auto_first", when="auto")
        # The builder panel is shorter than the page: keep this group from stretching into the gap.
        farm.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)

        # True 3-Column Aurora Glassmorphism Bento Grid (Option 2 layout)
        bento_wrap = QWidget()
        bento_wrap.setStyleSheet("background: transparent;")
        bento = QHBoxLayout(bento_wrap)
        bento.setContentsMargins(0, 0, 0, 0)
        bento.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(14)
        self.farms_overview_card = self._farms_overview_card()
        left_col.addWidget(self.farms_overview_card)
        left_col.addWidget(self._presets_card())
        left_col.addStretch(1)

        center_col = QVBoxLayout()
        center_col.setSpacing(14)
        self.home_panel = QWidget()
        self.home_panel.setStyleSheet("background: transparent;")
        home = QVBoxLayout(self.home_panel)
        home.setContentsMargins(0, 0, 0, 0)
        home.setSpacing(14)
        home.addWidget(self._session_card())
        home.addWidget(self._scout_card())
        center_col.addWidget(self.home_panel)
        self.builder_panel = self._builder_dashboard()
        center_col.addWidget(self.builder_panel)
        center_col.addStretch(1)

        right_col = QVBoxLayout()
        right_col.setSpacing(14)
        self.upgrades_card = self._upgrades_card()
        right_col.addWidget(self.upgrades_card)

        log_card = ElevatedCardWidget()
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(16, 14, 16, 14)
        log_layout.setSpacing(10)
        details = QHBoxLayout()
        details.addWidget(SubtitleLabel("Step-by-step log"))
        self.error_count = 0
        self.error_ticker = QLabel()
        self.error_ticker.setToolTip("Errors in the step-by-step log since COCFARM was opened (Clear starts again). "
                                     "To report one: Advanced → Help.")
        details.addSpacing(8)
        details.addWidget(self.error_ticker, 0, Qt.AlignVCenter)
        self._show_error_count()
        details.addStretch(1)
        log_layout.addLayout(details)
        btns = QHBoxLayout()
        btns.setSpacing(8)
        self.details_button = PushButton(FIF.VIEW, "Show the step-by-step log")
        self.details_button.setToolTip("Every step the bot takes, with times: useful when something goes wrong")
        self.details_button.clicked.connect(lambda: self._show_details(self.log_view.isHidden()))
        clear = PushButton(FIF.DELETE, "Clear")
        clear.clicked.connect(self._clear_log)
        self.clear_log_button = clear
        btns.addWidget(self.details_button)
        btns.addWidget(clear)
        btns.addStretch(1)
        log_layout.addLayout(btns)
        self.log_view = PlainTextEdit()
        self.log_view.setObjectName("logView")
        self.log_view.setReadOnly(True)
        self.log_view.setMinimumHeight(LOG_MIN)
        self.log_view.setMaximumBlockCount(LOG_LINES)  # (a day's run held it all: 500 MB at 50,000 lines)
        mono = QFont("Cascadia Mono")
        mono.setStyleHint(QFont.Monospace)
        mono.setPointSize(9)
        self.log_view.setFont(mono)
        self.log_view.setPlaceholderText("Nothing yet. Press Start (F5) and each step will appear here.")
        self.log_links = _LogLinks(self.log_view, self.go_to_setting)
        log_layout.addWidget(self.log_view)
        self._show_details(False)
        right_col.addWidget(log_card)
        right_col.addStretch(1)

        bento.addLayout(left_col, 27)
        bento.addLayout(center_col, 44)
        bento.addLayout(right_col, 29)
        page.add(bento_wrap)

        # The window resized, or a panel above the log grew, shrank or swapped: fit the log again.
        watcher = _Watcher(page, (QEvent.Resize, QEvent.Show, QEvent.Hide), self._fit_log_soon)
        for widget in (page.viewport(), self.home_panel, self.builder_panel):
            widget.installEventFilter(watcher)
        # The status panel above grows and shrinks as its text wraps: keep the watched view still.
        page.verticalScrollBar().rangeChanged.connect(self._keep_watch_view)
        anchor = _Watcher(page, (QEvent.Resize,), self._hold_watch_view)
        for widget in (self.status_card, self.farm_group):
            widget.installEventFilter(anchor)
        page.viewport().installEventFilter(_Watcher(page, (QEvent.Wheel,), self._stop_watching))
        page.verticalScrollBar().actionTriggered.connect(self._stop_watching)
        return page

    def _farms_overview_card(self) -> ElevatedCardWidget:
        """Compact frosted Active Farms list matching Option 2 top-left card."""
        card = ElevatedCardWidget()
        col = QVBoxLayout(card)
        col.setContentsMargins(16, 14, 16, 14)
        col.setSpacing(10)
        head = QHBoxLayout()
        head.addWidget(StrongBodyLabel("Farms"))
        head.addStretch(1)
        manage = PushButton(FIF.SETTING, "Farms")
        manage.setFixedHeight(26)
        manage.clicked.connect(lambda: self.show_page("Farms"))
        head.addWidget(manage)
        col.addLayout(head)
        self.farms_overview_body = QVBoxLayout()
        self.farms_overview_body.setSpacing(8)
        col.addLayout(self.farms_overview_body)
        self._refresh_farms_overview()
        return card

    def _refresh_farms_overview(self) -> None:
        if not hasattr(self, "farms_overview_body"):
            return
        while self.farms_overview_body.count():
            item = self.farms_overview_body.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        nums = instances.numbers() or [self.farm]
        for n in nums[:4]:
            row_box = QFrame()
            row_box.setObjectName("kpiTile")
            rl = QHBoxLayout(row_box)
            rl.setContentsMargins(12, 8, 12, 8)
            rl.setSpacing(8)
            info = QVBoxLayout()
            info.setSpacing(1)
            title = CaptionLabel(f"Farm {n}")
            tint(title, TEXT, "font-weight: 600;")
            acct_name = ""
            try:
                if n == self.farm:
                    acct_name = self.config.profiles.active or ""
                else:
                    acct_name = accounts.load_active(instances.config_path(n)).profiles.active or ""
            except Exception:
                acct_name = ""
            sub = _muted(CaptionLabel(acct_name or "No account yet"))
            info.addWidget(title)
            info.addWidget(sub)
            rl.addLayout(info, 1)
            running = self._running() if n == self.farm else False
            st_word = self.status_now.word if running else "READY"
            badge = pill(st_word, GOOD if running else ACCENT, SUBTLE)
            rl.addWidget(badge, 0, Qt.AlignVCenter)
            self.farms_overview_body.addWidget(row_box)

    def _show_details(self, on: bool) -> None:
        self.log_view.setVisible(on)
        self.clear_log_button.setVisible(on)
        self.details_button.setText("Hide the log" if on else "Show the step-by-step log")
        if on:
            self._fit_log_soon()

    def _presets_card(self) -> QWidget:
        """One-click optimization presets + live village/helper countdown summary."""
        from farmbot import presets

        card = ElevatedCardWidget()
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Minimum)
        col = QVBoxLayout(card)
        col.setContentsMargins(16, 14, 16, 14)
        col.setSpacing(8)
        col.addWidget(StrongBodyLabel("One-click strategy presets"))
        self.helper_pill = _muted(CaptionLabel(""))
        self.helper_pill.setWordWrap(True)
        col.addWidget(self.helper_pill)
        for preset in presets.PRESETS:
            btn = PushButton(FIF.PLAY, preset.name.replace("&", "&&"))
            btn.setObjectName("auroraPreset")
            btn.setMinimumHeight(36)
            btn.setToolTip(preset.summary)
            btn.clicked.connect(lambda _=False, pid=preset.id: self._apply_preset(pid))
            col.addWidget(btn)
        self._update_helper_pill()
        return card

    def _apply_preset(self, preset_id: str) -> None:
        from farmbot import presets, web_controller

        preset = presets.BY_ID.get(preset_id)
        if preset is None:
            return
        values = dict(self.collect())
        coerced = {p: web_controller._coerce_for_form(p, v) for p, v in preset.changes.items()}
        values.update(coerced)
        _, errors = validate(values)
        if errors:
            path, msg = next(iter(errors.items()))
            notice(InfoBarIcon.ERROR, "Preset could not be applied", f"{path}: {msg}", 8000, self)
            return
        for path in sorted(coerced, key=lambda p: (p in ("bot.mode", "schedule.enabled"), p)):
            self._set_value(path, coerced[path])
        self._autosave()
        notice(InfoBarIcon.SUCCESS, f"Applied: {preset.name}", preset.summary, 6000, self)

    def _update_helper_pill(self) -> None:
        if not hasattr(self, "helper_pill"):
            return
        village = self.current_village()
        if village is None:
            self.helper_pill.setText("Tip: connect or start once to track builders & helpers")
            return
        now_ts = time.time()
        upcoming = [t - now_ts for ts in village.finishing.values() for t in ts if t > now_ts]
        parts = [f"TH{village.town_hall}", f"{village.builders} builders", f"{len(upcoming)} upgrading"]
        if upcoming:
            mins = max(1, int(min(upcoming) // 60))
            parts.append(f"next done in {mins // 60}h {mins % 60}m" if mins >= 60 else f"next done in {mins}m")
        self.helper_pill.setText(" · ".join(parts))

    def _status_panel(self) -> QWidget:
        """The "what's happening" panel: what the bot does now or will do,
        a line each. The title bar has the state and Start; a strip down the
        left in the state's colour reads from across the room."""
        card = ElevatedCardWidget()
        card.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Maximum)  # as tall as its text, never stretched
        layout = QHBoxLayout(card)
        layout.setContentsMargins(20, 18, 24, 18)
        layout.setSpacing(18)
        self.state_strip = QFrame()
        self.state_strip.setFixedWidth(4)
        layout.addWidget(self.state_strip)
        self.big_state = QLabel("")  # (the state's word: the title bar shows it)
        self.big_state.hide()
        layout.addWidget(self.big_state)
        text = QVBoxLayout()
        text.setSpacing(4)
        text.addStretch(1)
        self.big_headline = SubtitleLabel("")
        self.big_headline.setWordWrap(True)
        self.big_hint = CaptionLabel("")  # (before Start: "Press Start (F5)", beside the title)
        tint(self.big_hint, MUTED)
        self.big_hint.hide()
        top = QHBoxLayout()
        top.addWidget(self.big_headline, 1)
        top.addWidget(self.big_hint, 0, Qt.AlignRight | Qt.AlignVCenter)
        text.addLayout(top)
        # A plan of 4 lines or more before Start fills two columns, not half the card; other states
        # (and a shorter plan) use the first only.
        self.big_detail = BodyLabel("")
        self.big_detail.setWordWrap(True)
        self.big_detail2 = BodyLabel("")
        self.big_detail2.setWordWrap(True)
        self.big_detail2.hide()
        columns = QHBoxLayout()
        columns.setSpacing(32)
        for w in (self.big_detail, self.big_detail2):
            w.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            columns.addWidget(w, 1)
        text.addLayout(columns)
        self.big_trouble = BodyLabel("")
        self.big_trouble.setWordWrap(True)
        tint(self.big_trouble, WARN)
        self.big_trouble.hide()
        text.addWidget(self.big_trouble)
        for w in (self.big_headline, self.big_detail, self.big_detail2, self.big_trouble):
            w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        text.addStretch(1)
        layout.addLayout(text, 1)
        buttons = QVBoxLayout()
        buttons.setSpacing(8)
        buttons.addStretch(1)
        self.big_primary = PrimaryPushButton("")
        self.big_primary.setMinimumWidth(150)
        self.big_primary.clicked.connect(self._big_primary_clicked)
        self.big_secondary = PushButton("")
        self.big_secondary.setMinimumWidth(150)
        self.big_secondary.clicked.connect(self._big_secondary_clicked)
        buttons.addWidget(self.big_primary)
        buttons.addWidget(self.big_secondary)
        buttons.addStretch(1)
        layout.addLayout(buttons)
        return card


    # ------------------------------------------------------------ history
    HISTORY_DAYS = 14  # days in the chart
    HISTORY_ROWS = 300  # latest attacks in the table
    # What the chart shows: label -> resources drawn.
    HISTORY_VIEWS = {"All loot": ("gold", "elixir", "dark"), "Gold only": ("gold",),
                     "Elixir only": ("elixir",), "Dark elixir only": ("dark",)}

    def _history(self) -> Page:
        page = Page("history", "History", "Every attack COCFARM has made: totals, loot per hour, the last two "
                    "weeks, and each attack.")
        top = QHBoxLayout()
        top.addStretch(1)
        refresh = PushButton(FIF.SYNC, "Refresh")
        refresh.clicked.connect(self._show_history)
        open_file = PushButton(FIF.DOCUMENT, "Open in a spreadsheet")
        open_file.setToolTip("Opens every attack in your spreadsheet app, e.g. Excel")
        open_file.clicked.connect(self._open_history_file)
        top.addWidget(refresh)
        top.addWidget(open_file)
        page.layout_.addLayout(top)

        grid = QGridLayout()
        grid.setSpacing(16)
        self.history_value: dict[str, QLabel] = {}
        self.history_note: dict[str, QLabel] = {}
        for col, (key, name) in enumerate((("today", "Today"), ("week", "Last 7 days"), ("all", "All time"),
                                           ("hour", "Per hour of play"))):
            card, value, note = self._stat(name, big=False)
            self.history_value[key], self.history_note[key] = value, note
            grid.addWidget(card, 0, col)
        # How the battles went (last 7 days): older attacks have no stars or searches logged.
        for col, (key, name) in enumerate((("wins", "Wins"), ("stars", "Stars and damage"),
                                           ("each", "Average per attack"), ("searches", "Bases searched"))):
            card, value, note = self._stat(name, big=False)
            self.history_value[key], self.history_note[key] = value, note
            grid.addWidget(card, 1, col)
        page.layout_.addLayout(grid)

        from qfluentwidgets import TableWidget

        # Each account set beside the others (last 7 days), every farm's attacks: shown with two or more.
        self.compare_title = StrongBodyLabel("Accounts side by side (last 7 days)")
        page.layout_.addWidget(self.compare_title)
        self.compare_table = TableWidget()
        headers = ["Account", "Attacks", "Won", "Stars", "Damage", "Bases\nsearched", "Gold + elixir\nper hour",
                   "Dark\nper hour"]
        self.compare_table.setColumnCount(len(headers))
        self.compare_table.setHorizontalHeaderLabels(headers)
        self.compare_table.verticalHeader().hide()
        self.compare_table.setEditTriggers(TableWidget.NoEditTriggers)
        self.compare_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.compare_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.compare_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.compare_table.setWordWrap(False)
        page.add(self.compare_table)

        from PySide6.QtCharts import QChart, QChartView
        from PySide6.QtGui import QPainter

        chart_card = ElevatedCardWidget()
        chart_card.setObjectName("chartCard")
        chart_box = QVBoxLayout(chart_card)
        chart_box.setContentsMargins(18, 14, 18, 14)
        chart_box.setSpacing(8)
        self.history_chart = QChart()
        self.history_chart.legend().setAlignment(Qt.AlignBottom)
        view = QChartView(self.history_chart)
        view.setRenderHint(QPainter.Antialiasing)
        view.setMinimumHeight(300)
        view.setStyleSheet("background: transparent;")
        show = QHBoxLayout()
        show.addWidget(StrongBodyLabel(f"Loot gained per day (last {self.HISTORY_DAYS} days)"))
        show.addStretch(1)
        show.addWidget(BodyLabel("Show"))
        self.history_view = ComboBox()
        self.history_view.addItems(list(self.HISTORY_VIEWS))
        self.history_view.setMinimumWidth(170)
        self.history_view.currentTextChanged.connect(lambda *_: self._show_history())
        show.addWidget(self.history_view)
        chart_box.addLayout(show)
        chart_box.addWidget(view)
        page.add(chart_card)

        from qfluentwidgets import TableWidget

        self.history_table = TableWidget()
        headers = ["Time", "Offered\ngold", "Offered\nelixir", "Offered\ndark", "Gained\ngold", "Gained\nelixir",
                   "Gained\ndark", "Stars"]  # two lines: narrower columns, so the amounts fit at the smallest
        self.history_table.setColumnCount(len(headers))
        self.history_table.setHorizontalHeaderLabels(headers)
        self.history_table.verticalHeader().hide()
        self.history_table.setEditTriggers(TableWidget.NoEditTriggers)
        self.history_table.setMinimumHeight(360)
        # The columns share the page's width: it all fits at the window's smallest (no sideways scrolling).
        header = self.history_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.Stretch)  # even columns, filling the page's width
        # ...but the time, the gains (their "+" makes them the widest) and the stars as wide as they are:
        # nothing is cut short, the offered amounts taking what's left.
        for column in (0, 4, 5, 6, 7):
            header.setSectionResizeMode(column, QHeaderView.ResizeToContents)
        self.history_table.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.history_table.setWordWrap(False)
        page.add(self.history_table)
        self._show_history()
        return page

    def _show_history(self) -> None:
        from datetime import date, timedelta

        from PySide6.QtCharts import QBarCategoryAxis, QBarSeries, QBarSet, QValueAxis
        from PySide6.QtWidgets import QTableWidgetItem

        from farmbot import history
        from farmbot.tasks.search import Loot

        path = instances.resolve(self.config, self.config.bot.history) if self.config.bot.history else None
        rows = history.read_all(path) if path else []
        days = history.daily_totals(rows)
        today = date.today()

        def total(since: date | None) -> tuple[int, Loot]:
            count, sum_ = 0, Loot(0, 0, 0)
            for day, (n, loot) in days.items():
                if since is None or day >= since:
                    count, sum_ = count + n, history.add(sum_, loot)
            return count, sum_

        def loot_text(loot: Loot) -> str:
            # No-break spaces: a narrow tile wraps between the amounts, not inside one.
            return " · ".join(f"{name} {_short(value)}" for name, value in
                              (("gold", loot.gold), ("elixir", loot.elixir), ("dark", loot.dark)))

        for key, since in (("today", today), ("week", today - timedelta(days=6)), ("all", None)):
            count, loot = total(since)
            self.history_value[key].setText(f"{count:,} attacks")
            self.history_note[key].setText(loot_text(loot) if count else "Nothing yet")
        recent = [r for r in rows if r.time.date() >= today - timedelta(days=6)]
        hourly = history.per_hour(recent)
        self.history_value["hour"].setText(_short(hourly.gold + hourly.elixir) if hourly else "—")
        self.history_note["hour"].setText(loot_text(hourly) + " (last 7 days)" if hourly
                                          else "Needs a few attacks in a row")
        self._show_battle_stats(history.summary(recent), loot_text)
        self._show_accounts(today - timedelta(days=6))

        from PySide6.QtCharts import QChart

        chart = self.history_chart
        chart.setTheme(QChart.ChartThemeDark if isDarkTheme() else QChart.ChartThemeLight)
        chart.setBackgroundVisible(False)
        chart.removeAllSeries()
        for axis in chart.axes():
            chart.removeAxis(axis)
        span = [today - timedelta(days=i) for i in range(self.HISTORY_DAYS - 1, -1, -1)]
        keys = list(self.HISTORY_VIEWS.values())[max(self.history_view.currentIndex(), 0)]  # (its text may be translated)
        names = {"gold": "Gold", "elixir": "Elixir", "dark": "Dark elixir"}
        values = {k: [max(getattr(days.get(day, (0, Loot(0, 0, 0)))[1], k), 0) for day in span] for k in keys}
        peak = max((v for vs in values.values() for v in vs), default=0)
        # Millions, or thousands when the bars are small (dark elixir on its own).
        scale, unit = (1_000_000, "Millions") if peak >= 1_000_000 or peak == 0 else (1_000, "Thousands")
        series = QBarSeries()
        for key in keys:
            bars = QBarSet(names[key])
            bars.setColor(QColor(str(RESOURCE_COLOURS[key])))
            for value in values[key]:
                bars.append(value / scale)
            series.append(bars)
        top = peak / scale

        def hovered(on: bool, index: int, bars) -> None:
            # The real amount under the mouse, not the rounded axis.
            from PySide6.QtWidgets import QToolTip

            if not on:
                QToolTip.hideText()
                return
            key = next(k for k in keys if names[k] == bars.label())
            QToolTip.showText(QCursor.pos(), f"{span[index]:%a %d %b}\n{names[key]}: {values[key][index]:,}")

        series.hovered.connect(hovered)
        chart.addSeries(series)
        x = QBarCategoryAxis()
        x.append([str(d.day) for d in span])  # day of the month: fits at the window's smallest
        x.setTitleText(f"{span[0]:%b %d} – {span[-1]:%b %d}")
        y = QValueAxis()
        y.setRange(0, max(top, 0.1) * 1.1)
        y.setLabelFormat("%.1f" if scale == 1_000_000 else "%.0f")
        y.setLabelsVisible(peak > 0)  # (nothing gained: 0.0, 0.0, 0.1, 0.1 up the side said nothing)
        y.setTitleText(unit)
        chart.addAxis(x, Qt.AlignBottom)
        chart.addAxis(y, Qt.AlignLeft)
        series.attachAxis(x)
        series.attachAxis(y)

        table = self.history_table
        # Newest first, by when they happened (the file can hold several
        # accounts' or runs' attacks out of order).
        latest = sorted(rows, key=lambda row: row.time, reverse=True)[:self.HISTORY_ROWS]
        table.setRowCount(len(latest))
        for r, row in enumerate(latest):
            gained = row.gained
            cells = [f"{row.time:%b %d  %H:%M}", f"{row.target.gold:,}", f"{row.target.elixir:,}",
                     f"{row.target.dark:,}"] + ([f"{gained.gold:+,}", f"{gained.elixir:+,}", f"{gained.dark:+,}"]
                                                if gained else ["—", "—", "—"])
            cells.append("—" if row.stars is None else f"{row.stars}★")
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                if 4 <= c <= 6 and not gained:
                    item.setToolTip("Not known: the loot screen after this attack couldn't be read")
                elif c == 7:
                    item.setToolTip(_battle_tip(row.stars, row.damage, row.searches))
                table.setItem(r, c, item)

    def _histories(self) -> list[tuple[str, list]]:
        """Every farm's attacks: ("Farm N", its rows), this farm's from its settings
        (the others' from theirs)."""
        from farmbot import history

        found = []
        for n in instances.numbers():
            try:
                cfg = self.config if n == self.farm else accounts.load_active(instances.config_path(n))
                if n != self.farm:
                    cfg.home = instances.folder(n)
                if cfg.bot.history:
                    found.append((f"Farm {n}", history.read_all(instances.resolve(cfg, cfg.bot.history))))
            except Exception as exc:  # (a farm whose settings don't read: left out)
                log.debug("Farm %d's history not read: %s", n, exc)
        return found

    def _show_accounts(self, since) -> None:
        """The accounts side by side (``since``: the first day counted); with
        fewer than two, the table is hidden."""
        from PySide6.QtWidgets import QTableWidgetItem

        from farmbot import history

        standings = history.by_account([r for _, rows in self._histories() for r in rows if r.time.date() >= since])
        table = self.compare_table
        shown = len(standings) >= 2
        table.setVisible(shown)
        self.compare_title.setVisible(shown)
        if not shown:
            return
        table.setRowCount(len(standings))
        for r, st in enumerate(standings):
            s, hour = st.summary, st.per_hour
            cells = [st.account, f"{s.attacks:,}", "—" if s.win_rate is None else f"{s.win_rate:.0%}",
                     "—" if s.stars is None else f"{s.stars:.1f} ★",
                     "—" if s.damage is None else f"{s.damage:.0f}%",
                     "—" if s.searches is None else f"{s.searches:.1f}",
                     _short(hour.gold + hour.elixir) if hour else "—", _short(hour.dark) if hour else "—"]
            for c, text in enumerate(cells):
                item = QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                table.setItem(r, c, item)
        table.setFixedHeight(table.horizontalHeader().height() + sum(table.rowHeight(i) for i in range(len(standings)))
                             + 4)

    def _show_battle_stats(self, s, loot_text) -> None:
        """The History page's second row: wins, stars, the average gain and
        searches over the last 7 days (``s``: a ``history.Summary``)."""
        week = " (last 7 days)"
        if s.win_rate is not None:
            self.history_value["wins"].setText(f"{s.win_rate:.0%}")
            self.history_note["wins"].setText(f"{s.wins:,} won · {s.losses:,} lost{week}")
        else:
            self.history_value["wins"].setText("—")
            self.history_note["wins"].setText("No stars read yet (older attacks have none)")
        self.history_value["stars"].setText("—" if s.stars is None else f"{s.stars:.1f} ★")
        self.history_note["stars"].setText(f"{s.damage:.0f}% damage on average{week}" if s.damage is not None
                                           else "Stars on average" + week if s.stars is not None
                                           else "Not read yet (older attacks have none)")
        if s.gained is None:
            self.history_value["each"].setText("—")
            self.history_note["each"].setText("Nothing yet")
        else:
            self.history_value["each"].setText(_short(s.gained.gold + s.gained.elixir))
            self.history_note["each"].setText(loot_text(s.gained) + week)
        if s.searches is None:
            self.history_value["searches"].setText("—")
            self.history_note["searches"].setText("Not read yet (older attacks have none)")
        else:
            self.history_value["searches"].setText(f"{s.searches:.1f}")
            self.history_note["searches"].setText(f"per attack · {s.total_searches:,} in all{week}")

    def _open_history_file(self) -> None:
        import os

        path = instances.resolve(self.config, self.config.bot.history) if self.config.bot.history else None
        if not path or not path.is_file():
            notice(InfoBarIcon.WARNING, "No history yet", "The file appears after the first attack.", duration=4000,
                   parent=self)
            return
        os.startfile(str(path.resolve()))  # Windows: opens with the default app for .csv

    def _builder_dashboard(self) -> QWidget:
        """Builder base mode, in one card: the battle's stage, this session's
        builder loot (big, in its colours), the counts, and the last battle."""
        panel = QWidget()
        box = QVBoxLayout(panel)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(12)
        card = ElevatedCardWidget()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(18, 14, 18, 14)
        layout.setSpacing(12)
        header = QHBoxLayout()
        header.addWidget(SubtitleLabel("Builder battle"))
        header.addSpacing(8)
        self.bb_stage = QLabel("")
        self.bb_stage.setAlignment(Qt.AlignCenter)
        header.addWidget(self.bb_stage, 0, Qt.AlignVCenter)
        header.addStretch(1)
        layout.addLayout(header)
        self._bb_stage("Waiting")

        self.bb_value: dict[str, QLabel] = {}
        self.bb_note: dict[str, QLabel] = {}
        self.bb_empty = _muted(BodyLabel("Loot and battle counts appear after the first battle."))
        self.bb_empty.setWordWrap(True)
        layout.addWidget(self.bb_empty)
        self.bb_loot = QWidget()  # shown from the first battle, in the empty line's place
        loot = QHBoxLayout(self.bb_loot)
        loot.setContentsMargins(0, 0, 0, 0)
        loot.setSpacing(12)
        for key, name in (("gold", "Builder gold"), ("elixir", "Builder elixir")):
            figure, value, note = self._loot_figure(key, name)
            self.bb_value[key], self.bb_note[key] = value, note
            loot.addWidget(figure, 1)
        layout.addWidget(self.bb_loot)
        row = QHBoxLayout()
        row.setSpacing(12)
        for key, name in (("battles", "Battles"), ("runtime", "Running for"), ("cart", "Elixir cart"),
                          ("walls", "Walls upgraded")):
            metric, value, note = self._metric(name)
            note.setWordWrap(True)  # four share the row: "Off (Builder base → Upgrades)" wraps, not cut short
            self.bb_value[key], self.bb_note[key] = value, note
            row.addWidget(metric, 1, Qt.AlignTop)  # (a wrapped note: the headings stay in line)
        layout.addLayout(row)
        self.bb_last = QWidget()
        last_box = QVBoxLayout(self.bb_last)
        last_box.setContentsMargins(0, 0, 0, 0)
        last_box.setSpacing(10)
        last_box.addWidget(self._divider())
        last = QHBoxLayout()
        last.setSpacing(16)
        head = _muted(CaptionLabel("Last battle".upper()))
        head.setFont(QFont(head.font().family(), 8, QFont.DemiBold))
        last.addWidget(head, 0, Qt.AlignTop)
        text = QVBoxLayout()
        text.setSpacing(0)
        self.bb_value["last"] = tabular(BodyLabel("—"))
        self.bb_note["last"] = _muted(CaptionLabel(""))
        for label in (self.bb_value["last"], self.bb_note["last"]):
            label.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
            text.addWidget(label)
        last.addLayout(text, 1)
        last_box.addLayout(last)
        layout.addWidget(self.bb_last)
        box.addWidget(card)
        self.bb_value["runtime"].setText("—")
        self.bb_session = {"gold": 0, "elixir": 0, "battles": 0, "second": 0, "walls": 0}
        self._bb_show({})
        self.bb_view = QLabel()
        self.bb_view.setAlignment(Qt.AlignCenter)
        self.bb_view.setToolTip("The result screen of the last builder battle.")
        self.bb_view.hide()
        box.addWidget(self.bb_view)
        return panel

    def _bb_stage(self, text: str) -> None:
        colours = {"Waiting": (MUTED, SUBTLE), "First base": ("#ffffff", "#c2410c"),
                   "Second base": ("#0b2e13", GOOD), "Done": ("#0b2e13", GOOD)}
        fg, bg = colours.get(text, (MUTED, SUBTLE))
        self.bb_stage.setText(text)
        tint(self.bb_stage, fg, f"background: {bg}; border-radius: 11px; padding: 3px 12px; font-weight: 600;")

    def _bb_show(self, battle: dict) -> None:
        """Update the builder panel; ``battle`` is the Bot's report on one battle (or empty)."""
        s = self.bb_session
        if battle:
            s["battles"] += 1
            s["second"] += battle.get("stages", 0) >= 2
            s["walls"] += battle.get("walls", 0)
            gained = battle.get("gained")
            if gained:
                s["gold"] += gained.gold
                s["elixir"] += gained.elixir
        played = bool(s["battles"])
        self.bb_empty.setVisible(not played)  # one line until there's something to show
        self.bb_loot.setVisible(played)
        self.bb_last.setVisible(played)
        for key in ("gold", "elixir"):
            self.bb_value[key].setText(_short(s[key]) if played else "—")
            self.bb_note[key].setText("Gained this session")
        self.bb_value["battles"].setText(f"{s['battles']:,}")
        self.bb_note["battles"].setText(f"Second base reached {s['second']}×" if s["battles"] else "")
        if battle:
            mins, secs = divmod(int(battle.get("seconds", 0)), 60)
            gained = battle.get("gained")
            self.bb_value["last"].setText(("Both bases" if battle.get("stages", 0) >= 2 else "First base only")
                                          + f"  ·  {mins}m {secs:02d}s")
            self.bb_note["last"].setText(f"Gained gold {gained.gold:+,} · elixir {gained.elixir:+,}" if gained
                                         else "Gain unknown: the resource bar couldn't be read.")
            if battle.get("screen") is not None:
                self.bb_view.setPixmap(to_pixmap(battle["screen"]).scaled(760, 320, Qt.KeepAspectRatio,
                                                                          Qt.SmoothTransformation))
                self.bb_view.show()
            cart_in = battle.get("cart_in")
            self.bb_value["cart"].setText("Collected" if battle.get("cart") else
                                          f"In {cart_in} battle{'s' if cart_in != 1 else ''}" if cart_in is not None else "Off")
        else:
            self.bb_value["last"].setText("—")
            self.bb_note["last"].setText("How far it got, how long it took, and what it brought in.")
            self.bb_value["cart"].setText("—" if self.config.builder.collect_cart else "Off")
        self.bb_note["cart"].setText(f"Every {self.config.builder.cart_every_min}"
                                     + (f"-{self.config.builder.cart_every_max}"
                                        if self.config.builder.cart_every_max != self.config.builder.cart_every_min else "")
                                     + " battles" if self.config.builder.collect_cart else "Turn it on: Builder base → Village")
        self.bb_value["walls"].setText(f"{s['walls']:,}")
        self.bb_note["walls"].setText("This session" if self.config.builder.walls else "Off (Builder base → Upgrades)")

    # ------------------------------------------------------------ settings pages
    def _home_village(self) -> TabbedPage:
        page = TabbedPage("home_village", "Home village", "Everything for farming the home village: which bases to "
                          "attack, how to attack them, and the chores in between.")
        page.tab("bases", "Bases to attack", "Amounts accept 500k, 1.5m or 1,500,000.", self._bases_tab)
        page.tab("attacking", "Attacking", build=_all(self._attacking_tab, self._attacking_end))
        page.tab("army", "Army", build=self._army_tab)
        page.tab("village", "Village", build=self._village_tab)
        page.tab("upgrades", "Upgrades", "Upgrades and walls, in the order under What to upgrade first (walls last by default).",
                 _all(self._upgrades_tab, self._walls_tab))
        page.tab("clan", "Clan", build=self._clan_tab)
        return page

    def _wars_and_raids(self) -> TabbedPage:
        page = TabbedPage("wars_and_raids", "Wars & raids", "The battles fought for stars, not loot: clan wars, "
                          "the Clan Capital's Raid Weekend and ranked battles. The army trained is used.")
        page.tab("wars", "Clan wars", build=self._wars_tab)
        page.tab("raids", "Raid Weekend", build=self._raid_weekend_tab)
        page.tab("ranked", "Ranked", build=self._ranked_tab)
        return page

    def _bases_tab(self, page: Page) -> None:
        loot = page.add(SettingCardGroup("Bases to attack"))
        w = SwitchButton()
        bind_switch(w)  # On/Off labels
        # Stored the other way round: "only look after the village" = not attacking.
        self._bind("search.maintain_only", Binding(lambda: not w.isChecked(), lambda v: w.setChecked(not v),
                                                   w.checkedChanged.connect, [w]))
        self._card(loot, "search.maintain_only", FIF.FLAG, "Attack bases",
                   "Off: it only collects, donates and looks after the village.", w)
        for kind, name in (("gold", "Gold"), ("elixir", "Elixir"), ("dark", "Dark elixir")):
            self.amount(loot, f"search.min_{kind}", icons.icon(kind, 28), f"At least this much {name.lower()}",
                        "Bases offering less are skipped. 0 ignores it.")
        for kind in ("gold", "elixir", "dark"):  # typed by you: kept from now on
            self.bindings[f"search.min_{kind}"].widgets[0].textEdited.connect(self._minimums_typed)
        self.suggested_switch = SwitchButton()
        bind_switch(self.suggested_switch)  # On/Off labels
        self.suggested_switch.setChecked(not self.config.search.minimums_by_hand)
        self.suggested_switch.checkedChanged.connect(self._suggested_switched)
        table = TransparentPushButton(FIF.VIEW, "See all")
        table.clicked.connect(self.show_suggested_table)
        self.suggested_card = self._card(loot, None, FIF.CERTIFICATE, "Suggested amounts", " ",
                                         self.suggested_switch, table)
        self.amount(loot, "search.min_total_loot", icons.icon("gold", 28), "Or at least this much total loot",
                    "Combined gold and elixir (plus dark elixir weight) required. 0 ignores it.")
        self.switch(loot, "search.match_any", FIF.FILTER, "Any one is enough",
                    "On: one amount above is enough. Off: a base must have them all.")
        self.switch(loot, "search.dead_base_only", FIF.FILTER, "Dead bases only",
                    "Only attack bases whose storages look mostly empty and outer collectors look full.")
        self.amount(loot, "search.dead_min_total", icons.icon("elixir", 28), "Dead-base minimum total loot",
                    "Combined gold and elixir required for a dead base (or fallback minimum). 0 ignores it.")
        self.number(loot, "search.min_loot_reach", FIF.ZOOM_OUT, "Skip bases whose loot sits deep",
                    "How far out the loot must sit, from the middle (0%) to the edge (100%). 0%: off.",
                    "% out")
        band = page.add(SettingCardGroup("Loot range (e.g. 700,000 – 800,000)"))
        self.switch(band, "search.range_enabled", FIF.ACCEPT, "Allow close bases in loot range",
                    "Accept bases between your Range from and main Minimum (e.g. 700,000 to 800,000) instead of "
                    "skipping close ones like 784k.")
        self.segments(band, "search.range_mode", FIF.TILES, "In-range match rule",
                      "Smart balance: combined Gold+Elixir must meet the range midpoint. Any in range: accept any base "
                      "meeting every Range from floor.",
                      {"balanced": "Smart balance", "any": "Any in range"}, width=130)
        self.amount(band, "search.range_gold", icons.icon("gold", 28), "Gold range from (min)",
                    "Lowest gold accepted inside the range (e.g. 700,000 for 7 lakh–8 lakh). 0 keeps main minimum.")
        self.amount(band, "search.range_elixir", icons.icon("elixir", 28), "Elixir range from (min)",
                    "Lowest elixir accepted inside the range (e.g. 700,000 for 7 lakh–8 lakh). 0 keeps main minimum.")
        self.amount(band, "search.range_dark", icons.icon("dark", 28), "Dark elixir range from (min)",
                    "Lowest dark elixir accepted inside the range. 0 keeps main minimum.")
        more = page.add(SettingCardGroup("While searching"))
        self.switch(more, "search.fast_search", Glyph.FAST, "Fast Next search",
                    "Uses tighter settle/polling delays and skips redundant OCR passes for higher attacks per hour.")
        self.share(more, "search.min_own_gold_share", icons.icon("gold", 28), "Don't search while my gold is below",
                   "A share of your gold storages: each Next costs gold. 0% always searches.",
                   "storage.gold", "gold")
        self.number(more, "search.max_searches", FIF.CANCEL, "Give up after",
                    "Bases skipped before it goes back to the village and starts over.", "bases")
        self.number_range(more, "search.lower_after", "search.lower_by", FIF.DOWN, "Lower the minimums after",
                          "A long search takes a little less, never under half the minimums; the next search "
                          "starts from them again. 0 bases never lowers them.", "% each time", "bases, by")
        self.switch(more, "search.sound_on_match", FIF.RINGER, "Sound on match",
                    "Beeps when it finds a base worth attacking.")
        self.depends("search.maintain_only", "search.min_gold", "search.min_elixir", "search.min_dark",
                     "search.min_total_loot", "search.match_any", "search.dead_base_only", "search.dead_min_total",
                     "search.range_enabled", "search.range_mode", "search.range_gold", "search.range_elixir",
                     "search.range_dark", "search.min_loot_reach", "search.fast_search", "search.min_own_gold_share",
                     "search.sound_on_match", "search.max_searches", "search.lower_after", when=False)
        self.depends("search.lower_after", "search.lower_by")
        self.depends("search.dead_base_only", "search.dead_min_total")
        self.depends("search.range_enabled", "search.range_mode", "search.range_gold", "search.range_elixir",
                     "search.range_dark")

    def _attacking_tab(self, page: Page) -> None:
        saved = page.add(SettingCardGroup("Saved setups"))
        self.setup_name = EditableComboBox()
        self.setup_name.setFixedWidth(200)
        self.setup_name.setPlaceholderText("Name a setup")
        load = PushButton(FIF.DOWNLOAD, "Load")
        load.setToolTip("Set every attack setting on this tab as the setup named here has them")
        load.clicked.connect(self._load_setup)
        keep = PushButton(FIF.SAVE, "Save")
        keep.setToolTip("Save this tab's attack settings under the name here (replacing one of that name)")
        keep.clicked.connect(self._save_setup)
        drop = TransparentPushButton(FIF.DELETE, "Delete")
        drop.clicked.connect(self._delete_setup)
        self._card(saved, None, FIF.BOOK_SHELF, "Attack setups",
                   "Save your attack settings under a name and load them later. Built-in strategies for each Town "
                   "Hall are listed too.", self.setup_name, load, keep, drop)
        self._show_setups()
        self.share_part = ComboBox()
        self.share_part.addItems(["Attack settings", "All settings"])
        self.share_part.setFixedWidth(160)
        copy_code = PushButton(FIF.COPY, "Copy code")
        copy_code.setToolTip("Copy a share code of these settings")
        copy_code.clicked.connect(self._copy_share_code)
        paste_code = PushButton(FIF.PASTE, "Paste code")
        paste_code.setToolTip("Load the settings of a share code you've copied")
        paste_code.clicked.connect(self._paste_share_code)
        history = PushButton(FIF.HISTORY, "History")
        history.setToolTip("Undo a copy, paste or setup load from the last 7 days")
        history.clicked.connect(self._show_settings_history)
        self._card(saved, None, FIF.SHARE, "Share codes",
                   "Settings as one line of text to share. Your emulator, alerts and storages never go in one.",
                   self.share_part, copy_code, paste_code, history)
        deploy = page.add(SettingCardGroup("Deploying"))
        grid = QWidget()
        grid.setLayoutDirection(Qt.LayoutDirection.LeftToRight)  # laid out like the map, in any language
        g = QGridLayout(grid)
        g.setContentsMargins(0, 6, 0, 6)
        g.setSpacing(6)
        buttons = {}
        for side, (r, c, label) in {"nw": (0, 0, "Top left"), "ne": (0, 1, "Top right"),
                                    "sw": (1, 0, "Bottom left"), "se": (1, 1, "Bottom right")}.items():
            b = toggle_button(label)
            b.setFixedWidth(128)
            g.addWidget(b, r, c)
            buttons[side] = b
        grid.setMinimumHeight(g.sizeHint().height())  # not squeezed: Arabic's dots below the line need it
        self._bind("attack.sides", bind_toggles(buttons))
        self._card(deploy, "attack.sides", FIF.MOVE, "Deploy from",
                   "Laid out like the map. Troops spread over the sides you turn on.", grid)
        self.segments(deploy, "attack.objective", Glyph.TARGET,
                      "Attack goal",
                      "Farming uses your usual settings. Balanced plans an entry and keeps loot stops. "
                      "Max stars fights to the result. Both tactical goals override league bonus farming.",
                      {"farming": "Farming", "balanced": "Balanced", "max_stars": "Max stars"}, width=106)
        self.segments(deploy, "attack.placement", FIF.MARKET,
                      "Troops go",
                      "Spread: all round. Toward the loot: next to the biggest loot. By the base: picked "
                      "for each base. Tactical: ONNX defense-guided entry corner with 2-corner funneling.",
                      {"spread": "Spread", "loot": "Toward the loot", "layout": "By the base",
                       "tactical": "Tactical"}, width=102)
        self.switch(deploy, "attack.training_capture", FIF.SAVE, "Save training screenshots",
                    "Keep up to 320 screenshots per profile on this computer.")
        self.switch(deploy, "attack.tactical_ai", Glyph.TARGET, "ONNX tactical base scanner",
                    "Runs local ONNX detection on scouted bases to map Air Defenses, Eagle Artillery, "
                    "Infernos, Scattershots, Sweepers, X-Bows & Clan Castle with zero cloud calls.")
        self.switch(deploy, "attack.tactical_funnel", Glyph.SPREAD, "2-corner funneling",
                    "Sends outer flank troops to clear corners before the main wave on focused attacks, "
                    "keeping Electro Dragons and core troops inside the base.")
        line = MoreCard("Where on a side", "Along the red line, or around the buildings")
        self.switch(line, "redline.enabled", Glyph.CROSSHAIR, "Follow the red line",
                    "Along the thin boundary the game draws around a base.")
        self.switch(line, "zone.enabled", FIF.LAYOUT, "Otherwise go around the buildings",
                    "Where there's no red line. Off: along fixed lines at the map's edges.")
        _add_expanding(deploy, line)
        self.segments(deploy, "attack.waves", FIF.ALIGNMENT, "Waves", "Split each troop type into this many waves.",
                      ["1", "2", "3"])
        pace = MoreCard("Deploy speeds", "How quickly troops and waves go down")
        self.speed(pace, "attack.troop_speed", FIF.SPEED_HIGH, "Troop speed", "How quickly single troops go down.")
        self.speed(pace, "attack.wave_speed", FIF.SPEED_MEDIUM, "Wave speed", "How quickly one wave follows another.")
        _add_expanding(deploy, pace)
        self.switch(deploy, "attack.speed_up", Glyph.FAST, "Play battles at 4x",
                    "Presses the 1x button as soon as it shows, while the army goes down.")
        self.switch(deploy, "attack.concurrent_speed_up", Glyph.FAST, "Monitor 4x speed continuously",
                    "Watches for the battle speed toggle right after first deployment even while heroes or spells run.")

    def _army_tab(self, page: Page) -> None:
        yours = page.add(SettingCardGroup("Your army"))
        self.text(yours, "attack.recipe", FIF.PEOPLE, "Army recipe",
                  "One of the game's saved recipes (Battle, Edit Army, Saved Recipes), by its name: the bot makes "
                  "it your army, and a setup keeps it. Empty: the army is left as it is.", 200)
        self.text(yours, "attack.star_bonus_recipe", FIF.PEOPLE, "Star-bonus recipe",
                  "Optional saved army recipe to switch to automatically while the daily Star Bonus is ready.", 200)
        from farmbot import army

        if army.ENABLED:  # (off until the next release: no Army card)
            self.read_army_button = PushButton(FIF.SYNC, "Read my army from the game")
            self.read_army_button.setToolTip("Reads your army from My Army (Battle, Edit Army), so a share code "
                                             "carries it. Nothing is started: the game must already be open.")
            self.read_army_button.clicked.connect(self._read_my_army)
            clear_army = TransparentPushButton(FIF.DELETE, "Clear")
            clear_army.clicked.connect(self._clear_army)
            self.army_card = self._card(yours, None, FIF.PEOPLE, "Army", "", self.read_army_button, clear_army)
            self._show_army()
        heroes = page.add(SettingCardGroup("Troops, heroes and siege machines"))
        self.switch(heroes, "attack.super_troops", FIF.ASTERISK, "Activate super troops",
                    "Before a battle, boosts the super troops in your army for 25,000 dark elixir each. Never "
                    "with a Super Potion or gems.")
        self.switch(heroes, "attack.use_siege", FIF.CAR, "Use siege machines",
                    "Off: they stay in the bar, and so do your Clan Castle troops, which ride inside one.")
        self.switch(heroes, "attack.hero_abilities", Glyph.BOLT, "Use hero abilities",
                    "Fires each hero's special ability once during the battle.")
        timing = MoreCard("Ability timing", "When each hero's ability fires")
        self.number(timing, "attack.hero_ability_delay", FIF.STOP_WATCH, "Ability after",
                    "Seconds after the heroes land.", "s")
        self.number(timing, "attack.ability_health", FIF.HEART, "Or when health drops to",
                    "Fires a hero's ability once it's this hurt instead of after the time above. 0% uses the time.", "%")
        self.number(timing, "attack.ability_max_wait", FIF.STOP_WATCH, "At the latest after",
                    "Heroes still unhurt by then fire anyway.", "s")
        _add_expanding(heroes, timing)
        self.depends("attack.hero_abilities", "attack.hero_ability_delay", "attack.ability_health",
                     "attack.ability_max_wait")
        self.segments(heroes, "attack.hero_walk", FIF.PEOPLE, "Hero walk",
                      "The Queen or the Royal Champion walks round the base first; the army follows her in.",
                      {"off": "Off", "queen": "Queen", "champion": "Champion"}, width=90)
        self.segments(heroes, "attack.warden_mode", FIF.PEOPLE, "Grand Warden",
                      "Flies with an air army, walks with a ground one. Off: as the game has him.",
                      {"auto": "Like the army", "ground": "Walks", "air": "Flies", "off": "Off"}, width=100)
        revive = QWidget()
        row = QHBoxLayout(revive)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        buttons = {}
        for key, name in (("king", "King"), ("queen", "Queen"), ("warden", "Warden"), ("champion", "Champion"),
                          ("prince", "Prince"), ("duke", "Duke")):
            b = toggle_button(name)
            b.setMinimumWidth(76)
            row.addWidget(b)
            buttons[key] = b
        self._bind("attack.revive_heroes", bind_toggles(buttons))
        self._card(heroes, "attack.revive_heroes", FIF.HEART, "Revive Spells bring back",
                   "Once a hero you pick falls, a Revive Spell brings them back, one spell each time. None "
                   "picked: whichever hero falls.", revive)
        walking = MoreCard("Walk timing", "How long she walks, and when she's hidden")
        self.number(walking, "attack.walk_time", FIF.STOP_WATCH, "The army follows at most after",
                    "Seconds after she goes down; the army goes in sooner if she falls.", "s")
        self.number(walking, "attack.walk_invisibility_health", FIF.HEART, "Invisibility from health",
                    "Once her health drops to this, Invisibility Spells keep her hidden, one after another.", "%")
        self.segments(walking, "attack.walk_fox", FIF.HIDE, "Her Spirit Fox",
                      "Its level: it hides her every so often, and the spells fill the gaps between.",
                      {"off": "None", "1-4": "1-4", "5-9": "5-9", "10": "10"}, width=55)
        self.switch(walking, "attack.walk_spear_early", FIF.SEND, "Rocket Spear ability at once",
                    "With the Rocket Spear, her ability fires as she goes in. Off: it waits for her last stand.")
        _add_expanding(heroes, walking)
        self.depends("attack.hero_walk", "attack.walk_time", "attack.walk_invisibility_health",
                     "attack.walk_fox", when=("queen", "champion"))
        self.depends("attack.hero_walk", "attack.walk_spear_early", when=("champion",))

        spells = page.add(SettingCardGroup("Spells"))
        self.segments(spells, "attack.spells", Glyph.FLASK, "Spells to cast",
                      "Auto: every spell in the bar, each played its own way (Earthquakes on the walls, Rage with "
                      "the troops, a Heal when a hero is hurt). Bat Spells only: the others stay in the bar.",
                      {"auto": "Auto", "bat": "Bat Spells only"}, width=112)
        self.switch(spells, "attack.unit_roles", Glyph.TARGET, "Troops and spells by role",
                    "Plays each troop and spell for its role: tanks first, then damage, with healers and spells "
                    "where they help.")
        self.switch(spells, "attack.smart_spells", Glyph.TARGET, "Live smart spell tracking",
                    "Tracks live troop clusters and enemy defense bars to place Heal, Rage, Freeze and Poison dynamically.")
        self.switch(spells, "attack.tactical_spells", Glyph.TARGET, "Tactical ONNX spell aiming",
                    "Replaces random spell drops with multi-target Air Defense Zaps, core Rage lead, and "
                    "defense-targeted Freeze onto active Eagle/Inferno/Scattershots.")
        self.number(spells, "attack.zaps_per_target", Glyph.BOLT, "Lightning per target",
                    "How many Lightning Spells go on each Air Defense before moving on to the next one.")
        self.number(spells, "attack.quakes_per_spot", Glyph.TARGET, "Earthquakes on one spot",
                    "Earthquake Spells go this many at a time on one spot (4 open the walls there for the troops); "
                    "the rest on another spot.")
        self.segments(spells, "attack.quake_aim", Glyph.TARGET, "Earthquakes go",
                      "Way in: on the walls before the troops go in. Middle: after the troops, round the middle.",
                      {"path": "Way in", "spots": "Middle"}, width=90)
        self.segments(spells, "attack.funnel", Glyph.SPREAD, "Funnel first",
                      "Troops or heroes clear the way in before the army, so it walks straight in.",
                      {"troops": "Troops", "heroes": "Heroes", "off": "Off"}, width=80)
        self.segments(spells, "attack.push_lead", Glyph.SPREAD, "Who leads",
                      "Which goes first behind the Earthquakes: the troops or the heroes.",
                      {"quakes": "Earthquakes", "heroes": "Heroes"}, width=100)
        self.shown_when("attack.spells", "attack.smart_spells", "attack.tactical_spells",
                        "attack.zaps_per_target", "attack.quakes_per_spot", "attack.quake_aim",
                        "attack.funnel", "attack.push_lead", when=("auto",))
        self.switch(spells, "attack.rage_ahead", Glyph.TARGET, "Rage ahead of the troops",
                    "When the army goes in from one side: Rage (and Haste) Spells one at a time just ahead of the "
                    "troops as they get there, each further in, not all at once round the base.")
        self.segments(spells, "attack.spell_placement", Glyph.SPREAD, "Spells go",
                      "One spot: every spell at once, on one spot. Spread: over the base.",
                      {"together": "One spot", "spread": "Spread"}, width=90)
        self.segments(spells, "attack.spell_spot", Glyph.TARGET, "The spot",
                      "Middle: the centre of the base. Random: a new spot each battle, in the middle half.",
                      {"middle": "Middle", "random": "Random"}, width=90)
        self.shown_when("attack.spell_placement", "attack.spell_spot", when="together")

    def _ranked_tab(self, page: Page) -> None:
        ranked = page.add(badged(SettingCardGroup("Ranked battles")))
        self.switch(ranked, "ranked.enabled", Glyph.TROPHY,
                    "Make the day's ranked attacks",
                    "Plays your ranked attacks for stars before farming. Sign up for the tournament in the game.")
        self.text(ranked, "ranked.recipe", FIF.PEOPLE, "Ranked army recipe",
                  "Saved recipe to switch to for ranked attacks. Empty keeps your regular recipe.", 200)
        self.depends("ranked.enabled", "ranked.recipe")

    def _attacking_end(self, page: Page) -> None:
        end = page.add(SettingCardGroup("Ending the battle"))
        self.switch(end, "attack.end_when_full", FIF.HOME, "End when storages are full",
                    "Ends the battle once the loot fills your storages. Off: it keeps attacking.")
        self.switch(end, "attack.league_bonus", Glyph.TROPHY, "League bonus farming",
                    "Attacks every base, drops the whole army at once and leaves at the damage below, "
                    "for the full league bonus.")
        self.number(end, "attack.league_bonus_damage", FIF.COMPLETED, "Leave at this damage",
                    "Overall Damage to reach before leaving (70% pays the full league bonus).", "%")
        self.shown_when("attack.league_bonus", "attack.league_bonus_damage")
        self.switch(end, "attack.star_bonus", Glyph.TROPHY, "Earn the daily Star Bonus",
                    "Battles are fought for stars until the day's five Star Bonus stars are lit.")
        self.number(end, "attack.end_at_damage", FIF.COMPLETED, "End at this damage",
                    "Overall Damage to end the battle at; what's earned is kept. 0: off.", "%")
        self.number(end, "attack.end_at_stars", Glyph.TROPHY, "End at this many stars",
                    "Stars to end the battle at (3 ends it by itself). 0: off.")
        # (league bonus farming leaves at its own damage: these don't apply then)
        self.shown_when("attack.league_bonus", "attack.end_at_damage", "attack.end_at_stars", when=False)
        self.switch(end, "attack.end_when_no_loot", FIF.RETURN, "Leave when the loot stops",
                    "Ends the battle early once no more loot is coming in.")
        leaving = MoreCard("When exactly to leave", "How long without loot, or how much loot is enough")
        self.number(leaving, "attack.no_loot_seconds", FIF.STOP_WATCH, "No loot for",
                    "Seconds without any loot before leaving.", "s")
        self.depends("attack.end_when_no_loot", "attack.no_loot_seconds")
        self.number(leaving, "attack.end_at_loot_share", FIF.COMPLETED, "Leave once this much loot is taken",
                    "Share of the base's loot to take before leaving. 0 waits for the rules above.", "%")
        _add_expanding(end, leaving)

        # (only some special events have them: folded, so the tab reads as usual the rest of the time)
        events = page.add(SettingCardGroup("Special events"))
        rewards = MoreCard("Reward popups", "Only in special events with \"Pick a Reward!\" popups")
        picks = {"left": "Left", "middle": "Middle", "right": "Right", "recommended": "Recommended"}
        for path, title in (("attack.reward_first", "First reward popup"),
                            ("attack.reward_second", "Second reward popup"),
                            ("attack.reward_final", "Final reward popup (100%)")):
            self.segments(rewards, path, FIF.CHECKBOX, title,
                          "Event battles offer cards to pick: the one taken here (Recommended: the game's "
                          "thumbs-up). A troop picked is placed, a spell cast.",
                          picks, width=105)
        _add_expanding(events, rewards)

    def _village_tab(self, page: Page) -> None:
        village = page.add(SettingCardGroup("Collecting"))
        self.switch(village, "bot.collect_resources", Glyph.COLLECT, "Collect resources",
                    "Empties full collectors between attacks.")
        self.toggle_row(village, Glyph.COIN_DROP, "Collectors", "Which kinds it empties.",
                        {"bot.collect_gold": "Gold", "bot.collect_elixir": "Elixir", "bot.collect_dark": "Dark",
                         "bot.collect_ice": "Ice"})
        when = MoreCard("When to collect", "Every few rounds or minutes, at Start and after a break")
        self.number(when, "bot.collect_every", FIF.DATE_TIME, "Every",
                    "1 = every round (a round is an attack, or a wait with attacking off).", "rounds")
        self.number_range(when, "bot.collect_minutes_min", "bot.collect_minutes_max", FIF.STOP_WATCH,
                          "And every", "Minutes, picked at random each time, whatever the rounds say. With "
                          "attacking off, this is the timer to use. 0 to 0 = not by time.", "min")
        self.switch(when, "bot.collect_on_start", FIF.PLAY, "Collect when it starts",
                    "The first round after Start empties the collectors.")
        self.switch(when, "bot.collect_after_break", FIF.CAFE, "Collect after a break",
                    "The first round after a break, or after the schedule's off hours, empties them too.")
        _add_expanding(village, when)
        self.depends("bot.collect_resources", "bot.collect_gold", "bot.collect_elixir", "bot.collect_dark",
                     "bot.collect_ice", "bot.collect_every", "bot.collect_minutes_min", "bot.collect_minutes_max",
                     "bot.collect_on_start", "bot.collect_after_break")
        self.switch(village, "bot.collect_loot_cart", FIF.SHOPPING_CART, "Collect the loot cart",
                    "Empties the loot cart when it shows \"Collect\".")
        self.switch(village, "bot.craft_event", ICON_TOOLS, "Craft Event orders",
                    "While the Crafting Station is in the village: once a material is full, crafts every "
                    "free order it can. Never Refresh, Trade or the Craft Pass.")
        self.switch(village, "bot.use_snacks", FIF.CAFE, "Use snacks and potions",
                    "Uses every item marked Use in the box left of Build.")
        self.switch(village, "bot.clear_gravestones", FIF.BROOM, "Clear gravestones",
                    "After someone attacks you, taps a gravestone once: that clears them all.")
        obstacle_help = "Targets ordinary obstacles and Gem Boxes. Seasonal decorations are unsupported."
        obstacles = FoldCard(FIF.BROOM, "Remove obstacles", obstacle_help)
        master = SwitchButton()
        master.setAccessibleName(tr("Remove obstacles"))
        master.setToolTip(obstacle_help)
        self._bind("bot.remove_obstacles", bind_switch(master))
        obstacles.addWidget(master)
        obstacles.card.expandButton.setAccessibleName(tr("Choose obstacle types"))
        choices = QGridLayout()
        choices.setContentsMargins(24, 8, 24, 12)
        elixir = "Uses elixir above the configured wall reserve."
        for index, (kind, label, reserve) in enumerate((
            ("trees", "Trees", elixir), ("bushes", "Bushes", elixir), ("trunks", "Trunks", elixir),
            ("mushrooms", "Mushrooms", "Uses 100 elixir above the configured wall reserve."),
            ("stones", "Stones", "Uses gold above the configured matchmaking reserve."),
            ("gem_boxes", "Gem Boxes", "Uses 1,000 elixir above the configured wall reserve."),
        )):
            box = CheckBox(label)
            reserve = tr(reserve)
            box.setToolTip(f"{reserve} Add local obstacle pictures in Advanced → Pictures.")
            self._bind(f"bot.remove_{kind}", Binding(box.isChecked, box.setChecked, box.toggled.connect, [box]))
            choices.addWidget(box, index // 3, index % 3)
        obstacles.viewLayout.addLayout(choices)
        _add_expanding(village, obstacles)
        self.switch(village, "bot.collect_treasury", Glyph.CASTLE, "Collect the Clan Castle treasury",
                    "Collects the Clan Castle's treasury every few hours, unless the storages are full.")
        self._storage_group(page, "home")
        village = page.add(SettingCardGroup("Village data"))
        self.switch(village, "bot.read_village", FIF.DICTIONARY, "Read the village data once a day",
                    "Reads your Town Hall and buildings from the game's Data Export, once a day.")
        look = PushButton(FIF.VIEW, "Show")
        look.clicked.connect(self.show_village)
        self.village_card = self._card(village, None, FIF.DOCUMENT, "Your village data",
                                       "What the game's export says: your Town Hall, buildings and army.", look)
        self._note(page, self._template_note("Collecting resources", "Collecting the loot cart"))

    def _upgrades_tab(self, page: Page) -> None:
        self._advice_panel(page)
        ups = page.add(SettingCardGroup("Upgrades"))
        self.switch(ups, "upgrade.enabled", FIF.UP, "Upgrade automatically", UPGRADE_HELP)
        self._start_amounts(ups)
        self.upgrade_list = self.priority(ups, "upgrade.order", "What to upgrade first",
                      ORDER_HELP,
                      {"pets": ("upgrade.pets", FIF.LEAF, "Pets", ("dark",)),
                       "hero": ("upgrade.heroes", Glyph.CROWN, "Heroes", ("elixir", "dark")),
                       "research": ("upgrade.lab", FIF.EDUCATION, "Research", ("elixir", "dark")),
                       "equipment": ("upgrade.equipment", ICON_TOOLS, "Hero equipment", ("ore",)),
                       "building": ("upgrade.buildings", FIF.HOME, "Buildings", ("gold", "elixir", "dark")),
                       "walls": ("walls.enabled", FIF.TILES, "Walls", ("gold", "elixir"))},
                      mirrored=("walls",))
        self.segments(ups, "upgrade.first", FIF.PIN, "Buildings: this kind first",
                      FIRST_HELP,
                      {"none": "Any", "defense": "Defenses", "resource": "Resources", "army": "Army"}, width=90)
        from farmbot.tasks.row_names import HOME_BUILDINGS, HOME_EQUIPMENT, HOME_RESEARCH, PET_PICKS

        self.pickers = getattr(self, "pickers", {})
        # The time left on what's upgrading, kept current.
        self.busy_timer = QTimer(self)
        self.busy_timer.setInterval(60_000)
        self.busy_timer.timeout.connect(lambda: self._grey_done(self.current_village()))
        self.busy_timer.start()
        self.pickers["upgrade.only"] = self._picker(ups, "upgrade.only", HOME_BUILDINGS, "Only these buildings",
                                                    ONLY_HELP, "buildings")
        self.pickers["upgrade.research_only"] = self._picker(
            ups, "upgrade.research_only", HOME_RESEARCH, "Only this research", RESEARCH_HELP,
            "troops and spells", tiles=True)
        self._plans_card(ups)
        self.pickers["upgrade.equipment_only"] = self._picker(
            ups, "upgrade.equipment_only", HOME_EQUIPMENT, "Only this equipment", EQUIPMENT_HELP, "equipment",
            tiles=True)
        self.pickers["upgrade.pets_only"] = self._picker(
            ups, "upgrade.pets_only", {"Pets": PET_PICKS}, "Only these pets",
            "Only upgrade these Pet House pets, in this order. Empty upgrades any unlocked pet.",
            "pets", tiles=True)
        self.switch(ups, "upgrade.new_buildings", FIF.ADD, "Build new buildings",
                    "Builds what your Town Hall has unlocked before upgrading, new walls included.")
        self.switch(ups, "upgrade.town_hall", FIF.HOME_FILL, "Upgrade the Town Hall",
                    "First among the buildings, once gold is full. While it can't be (the game wants other "
                    "buildings built first), the next upgrade is started instead.")
        helpers = MoreCard("Helpers and resting", "The Builder's Apprentice, the Lab Assistant, and resting "
                           "between upgrades")
        self.switch(helpers, "upgrade.wait_for_town_hall", Glyph.MOON, "Rest while the Town Hall upgrades",
                    "With nothing left to upgrade, closes the game until the Town Hall upgrade is done.")
        self.switch(helpers, "upgrade.apprentice", FIF.PEOPLE, "Put the Builder's Apprentice to work",
                    "Puts him on the upgrade with the most time left. Nothing is paid.")
        self.switch(helpers, "upgrade.lab_assistant", FIF.EDUCATION, "Put the Lab Assistant to work",
                    "Puts him on the research with the most time left. Nothing is paid.")
        self._when_builders_busy(ups)  # (the bigger choice first, the helpers folded under it)
        _add_expanding(ups, helpers)
        self.builders_card = self._builders(
            ups, "upgrade.builders", "Builders upgrades may keep busy; the rest stay free for walls. "
                                     "Default: all but one.")
        self.depends("upgrade.enabled", "upgrade.start_gold", "upgrade.start_elixir", "upgrade.start_dark",
                     "upgrade.order", "upgrade.pets", "upgrade.pets_only", "upgrade.heroes", "upgrade.lab",
                     "upgrade.buildings", "upgrade.first", "upgrade.only", "upgrade.research_only", "upgrade.plans",
                     "upgrade.equipment", "upgrade.equipment_only",
                     "upgrade.new_buildings",
                     "upgrade.town_hall",
                     "upgrade.wait_for_town_hall", "upgrade.apprentice", "upgrade.lab_assistant",
                     "upgrade.builders")  # (not wake_up or pause_when_idle: the builder base's upgrades use it too)
        self.depends("upgrade.only", "upgrade.first", when=[])  # (picked buildings: no kind goes first)
        self.depends("upgrade.buildings", "upgrade.only")
        self.depends("upgrade.lab", "upgrade.research_only")
        self.depends("upgrade.equipment", "upgrade.equipment_only")
        self.depends("upgrade.pets", "upgrade.pets_only")
        # (the tab's note on missing pictures: after the walls, below)

    def _plans_card(self, group) -> None:
        """Upgrade plans by Town Hall level (``upgrade.plans``): the picks
        above kept for a level, used in their place while the village is at
        it (``farmbot/thplans.py``)."""
        from farmbot import thplans

        level = ComboBox()
        level.addItems([f"Town Hall {n}" for n in thplans.LEVELS])
        level.setMinimumWidth(130)
        keep = PushButton(FIF.SAVE, "Keep the picks")
        remove = PushButton(FIF.DELETE, "Remove")
        held = {"plans": {}}
        callbacks: list = []
        intro = ("Save the picks above as a Town Hall level's plan. It's used while your village is at that level.")

        def chosen() -> int:
            return level.currentIndex() + thplans.LEVELS.start

        def show() -> None:
            plans = held["plans"]
            village = self.current_village()
            now = village.town_hall if village is not None else None
            lines = [f"TH {lv}{' (now)' if now and int(lv) == now else ''}: {thplans.describe(plan)}"
                     for lv, plan in plans.items()]
            # Each part in the window's language: the joined text is none the catalog has.
            card.help_text = tr(intro) + ("\n" + "\n".join(lines) if lines else tr("\nNo plans yet."))
            card.setContent(card.help_text)
            remove.setEnabled(str(chosen()) in plans)

        def set_plans(value) -> None:
            held["plans"] = thplans.clean(value)
            show()

        def changed() -> None:
            show()
            for cb in callbacks:
                cb()

        def keep_picks() -> None:
            only, research = self.bindings["upgrade.only"].get(), self.bindings["upgrade.research_only"].get()
            held["plans"] = thplans.with_plan(held["plans"], chosen(), only, research)
            changed()

        def remove_plan() -> None:
            held["plans"] = thplans.with_plan(held["plans"], chosen(), [], [])
            changed()

        keep.clicked.connect(keep_picks)
        remove.clicked.connect(remove_plan)
        level.currentIndexChanged.connect(lambda *_: show())
        card = self._card(group, "upgrade.plans", FIF.CALENDAR, "Plans by Town Hall level", intro,
                          level, keep, remove)
        village = self.current_village()
        if village is not None and village.town_hall in thplans.LEVELS:
            level.setCurrentIndex(village.town_hall - thplans.LEVELS.start)  # (the village's level first)
        self._bind("upgrade.plans", Binding(lambda: dict(held["plans"]), set_plans, callbacks.append,
                                            [level, keep, remove]))
        show()

    def _walls_tab(self, page: Page) -> None:
        walls = page.add(SettingCardGroup("Walls"))
        self.switch(walls, "walls.enabled", FIF.TILES, "Upgrade walls with spare loot",
                    "Between attacks, as many of the cheapest walls as the spare loot covers. Off by default: "
                    "it spends loot.")
        self.segments(walls, "walls.use", FIF.TAG, "Pay with", "Which resource may go on walls.",
                      {"gold": "Gold", "elixir": "Elixir", "both": "Either"}, width=90)
        self.share(walls, "walls.keep_gold", icons.icon("gold", 28), "Keep this much gold",
                   "A share of your gold storages; walls get only what's above it, and never the gold searching "
                   "needs.", "storage.gold", "gold")
        self.share(walls, "walls.keep_elixir", icons.icon("elixir", 28), "Keep this much elixir",
                   "A share of your elixir storages; walls get only what's above it.", "storage.elixir",
                   "elixir")
        self.switch(walls, "walls.only_when_full", FIF.SAVE, "Only when storage is full",
                    "Spends gold or elixir on walls only once its storages are full.")
        self.number(walls, "walls.save_minutes", FIF.STOP_WATCH, "Save for a builder about to finish",
                    "While an upgrade ends within this time, walls only take from full storages. 0: off.", "min")
        self.depends("walls.enabled", "walls.use", "walls.keep_gold", "walls.keep_elixir",
                     "walls.only_when_full", "walls.save_minutes")
        self._note(page, self._template_note("Upgrading walls", "Upgrades"))

    # ------------------------------------------------------------ attack setups
    def _setups_file(self) -> Path:
        from farmbot import setups

        return setups.path_for(self.config_path)

    def _show_setups(self, current: str = "") -> None:
        from farmbot import setups, strategies

        village = self.current_village()
        names = list(setups.load_all(self._setups_file())) + [
            s.name for s in strategies.ordered(village.town_hall if village is not None else None)]
        self.setup_name.clear()
        self.setup_name.addItems(names)
        self.setup_name.setText(current)

    def _save_setup(self) -> None:
        from farmbot import setups

        if not self._autosave():
            notice(InfoBarIcon.ERROR, "Not saved", "A setting has a mistake: fix the red text first.",
                   duration=4000, parent=self)
            return
        try:
            name = setups.save(self._setups_file(), self.setup_name.text(), self.config.attack)
        except (ValueError, OSError) as exc:
            notice(InfoBarIcon.WARNING, "Not saved", str(exc).capitalize(), duration=4000, parent=self)
            return
        self._show_setups(name)
        notice(InfoBarIcon.SUCCESS, "Setup saved", f"\"{name}\" can be loaded again from here.", duration=3000,
               parent=self)

    def _load_setup(self) -> None:
        from farmbot import setups, strategies
        from farmbot.config import Config

        name = self.setup_name.text().strip()
        builtin = strategies.named(name)
        if builtin is not None:
            self._load_strategy(builtin)
            return
        data = setups.load_all(self._setups_file()).get(name)
        if data is None:
            notice(InfoBarIcon.WARNING, "No such setup", "Pick a saved setup from the list first.", duration=3000,
                   parent=self)
            return
        try:
            theirs = setups.attack_of(data)
        except (ValueError, TypeError) as exc:
            notice(InfoBarIcon.ERROR, "Can't load it", str(exc), duration=5000, parent=self)
            return
        from farmbot.config import clean_army

        self._autosave()  # (the tab as shown; a mistake in it stays to be fixed)
        new = copy.deepcopy(self.config)
        for path in form_values(Config()):  # the attack settings on the window, and the army (kept by the setup too)
            if path.startswith("attack."):
                key = path.split(".", 1)[1]
                setattr(new.attack, key, copy.deepcopy(getattr(theirs, key)))
        new.attack.army = clean_army(theirs.army)
        if self._review_and_apply(f"Load \"{name}\"?", f'Loaded setup "{name}"', new):
            notice(InfoBarIcon.SUCCESS, "Setup loaded", f"The attack settings are now \"{name}\"'s.", duration=3000,
                   parent=self)

    def _copy_share_code(self) -> None:
        from farmbot import sharing

        if not self._autosave():
            notice(InfoBarIcon.ERROR, "Not copied", "A setting has a mistake: fix the red text first.",
                   duration=4000, parent=self)
            return
        part = "all" if self.share_part.currentIndex() == 1 else "attack"
        QApplication.clipboard().setText(sharing.make_code(self.config, part, self.setup_name.text()))
        notice(InfoBarIcon.SUCCESS, "Code copied", "Whoever copies it can load it with "
               "Paste code.", duration=4000, parent=self)

    def _paste_share_code(self) -> None:
        from farmbot import sharing

        self._autosave()  # (the settings as shown; a mistake in them stays to be fixed)
        try:
            shared = sharing.read_code(QApplication.clipboard().text())
            shown = sharing.applied(self.config, shared)
        except ValueError as exc:
            notice(InfoBarIcon.WARNING, "Can't load it", str(exc).capitalize(), duration=6000, parent=self)
            return
        label = f'Pasted code "{shared.name}"' if shared.name else "Pasted code"
        if self._review_and_apply("Load this share code?", label, shown):
            notice(InfoBarIcon.SUCCESS, "Code loaded", "The settings are now the code's. History undoes it.",
                   duration=4000, parent=self)

    def _show_settings_history(self) -> None:
        """The copies, pastes and setup loads of the last week, to undo one."""
        self._flush_save()
        box = HistoryDialog(snapshots.load(snapshots.path_for(self.config_path), self.config.profiles.active or ""),
                            self)
        if box.exec() and box.chosen is not None:
            self._restore(box.chosen)

    def _restore(self, snap: snapshots.Snapshot) -> bool:
        """The settings ``snap`` kept, put back (reviewed first). True once done."""
        self._autosave()  # (the settings as shown; a mistake in them stays to be fixed)
        try:
            new, skipped = snapshots.restored(self.config, snap)
        except ValueError as exc:
            notice(InfoBarIcon.WARNING, "Can't restore it", str(exc).capitalize(), duration=6000, parent=self)
            return False
        if skipped:
            log.info("Restore of %r: %s not put back (gone or changed since)", snap.label, ", ".join(skipped))
        if not self._review_and_apply("Restore these settings?", f"Restored {snap.label}", new):
            return False
        notice(InfoBarIcon.SUCCESS, "Restored", "Some settings couldn't be restored: they've changed since."
               if skipped else "The settings are back as they were.", duration=4000, parent=self)
        return True

    def _review_and_apply(self, title: str, label: str, new: Config) -> bool:
        """The settings ``new`` would change, shown in the Review window; on
        Apply, the old values kept a week (History) and the new ones put in.
        True once applied."""
        from farmbot import army

        changed = snapshots.changes(self.config, new)
        wanted = new.attack.army if any(c.path == "attack.army" for c in changed) else []
        kept, problems = self._army_fit(wanted)
        box = ReviewDialog(title, review_rows(changed, self.cards, self.config, new), wanted or None,
                           army.short_of(wanted, kept) if wanted else set(),
                           [_army_problem(line) for line in problems], self.library().root, self)
        if not box.exec() or not changed:
            return False
        try:
            snapshots.record(snapshots.path_for(self.config_path), self.config.profiles.active or "", label, changed)
        except OSError:
            log.warning("Settings history not saved", exc_info=True)
            notice(InfoBarIcon.WARNING, "No undo saved", "The settings history couldn't be written, so History "
                   "can't undo this one.", duration=6000, parent=self)
        values = form_values(new)
        for change in changed:
            section, key = change.path.split(".", 1)
            if change.path in BY_PATH and change.path in values:
                self._set_value(change.path, values[change.path])
            else:  # (not on the window: kept in the settings file)
                setattr(getattr(self.config, section), key, copy.deepcopy(getattr(getattr(new, section), key)))
        self._show_army()
        self._changed()
        return True

    # The army (attack.army): read from the game, shown, checked against the account a code is loaded on.
    def _army_fit(self, wanted: list) -> tuple[list, list[str]]:
        """``army.fit`` for the account in use: the army it can take, and
        what of ``wanted`` it can't (lines: none for an empty army), with
        what the bot can't pick for want of a picture."""
        from farmbot import army, armydata
        from farmbot.tasks import army as army_reading

        if not wanted:
            return [], []
        profile = self.config.profiles.active or None
        try:
            have = armydata.have(self.village_file(profile), self.army_file(profile))
        except Exception:  # no farm folder yet
            log.debug("No village data to check the army with", exc_info=True)
            have = army.Have(None, None)
        root = self.library().root
        return army.fit(wanted, have, lambda unit: army_reading.has_picture(unit, root))

    def _show_army(self) -> None:
        """The Army card: attack.army as a short list, or what an empty one means."""
        from farmbot import army

        card = getattr(self, "army_card", None)
        if card is None:  # (the Attack tab isn't built yet: shown when it is)
            return
        wanted = self.config.attack.army
        summary = army.describe(wanted) if wanted else ""
        card.contentLabel.setText(f"{summary}\nThe Army recipe above isn't used while an army is set." if summary
                                  else "None: the army is left as it is (or the recipe above makes it)")
        if "attack.recipe" in self.bindings:  # (greyed: an army set wins over it)
            self.bindings["attack.recipe"].enable(not wanted)
        card._fit_soon()

    def _take_army(self, read: list) -> None:
        """An army read in the game: attack.army from now on (saved)."""
        from farmbot.config import clean_army

        self.config.attack.army = clean_army(read)
        self._show_army()
        self._changed()

    def _clear_army(self) -> None:
        self.config.attack.army = []
        self._show_army()
        self._changed()

    def _watch_army_file(self) -> Path | None:
        """The army file of the account in use, looked at once so only a
        newer army in it is taken (None: no farm folder yet)."""
        from farmbot import armydata

        try:
            path = self.army_file(self.config.profiles.active or None)
        except Exception:  # no farm folder yet
            return None
        if path not in self._army_seen:
            self._army_seen[path] = (_stamp(path), armydata.load(path).get("army"))
        return path

    def _look_for_read_army(self) -> None:
        """Each second: an army the bot read (its army file newer, with
        another army in it, or the one asked for) goes in attack.army."""
        from farmbot import armydata

        path = self._watch_army_file()
        if path is None:
            return
        stamp, before = self._army_seen[path]
        now = _stamp(path)
        if now != stamp:
            read = armydata.load(path).get("army")
            self._army_seen[path] = (now, read)
            if isinstance(read, list) and (read != before or path in self._army_asked):
                self._army_asked.discard(path)
                self._take_army(read)
        if path in self._army_asked and (self.config.profiles.active or "") not in self.read_army:
            if _stamp(path) != self._army_seen[path][0]:
                return  # (just written: taken at the next look)
            self._army_asked.discard(path)  # the bot read nothing (it said why in the log)
            notice(InfoBarIcon.WARNING, "Army", "The bot couldn't read your army: the log says why", duration=6000,
                   parent=self)

    def _read_my_army(self) -> None:
        """Read my army from the game. A farm playing: its bot reads it at
        this profile's next visit home. Stopped: read now, from the game as
        it is (the emulator and the game must be open on the village, on this
        profile's account: nothing is started, set up or closed)."""
        profile = self.config.profiles.active or ""
        path = self.army_file(profile or None)
        if self._running():
            self.read_army.add(profile)
            self._army_asked.add(path)
            notice(InfoBarIcon.INFORMATION, "Army", "The bot reads it on its next visit home", duration=4000,
                   parent=self)
            return
        self.read_army_button.setEnabled(False)
        self._army_reading = True
        picture = self.profiles.mask(profile) if profile else None

        def work() -> None:
            try:
                game = self._army_game()
                said = ("Start the game on this account first" if game is None
                        else self._read_army_in(game, path, profile, picture))
            except Exception as exc:
                log.warning("Couldn't read the army: %s", diag.failure(exc))
                diag.traceback_to_file(log, exc)
                said = f"Couldn't read the army: {exc}"
            self.events.put(("call", lambda: self._army_read(path, profile, picture is None, said)))

        self._spawn(work)

    def _army_device(self):
        """This farm's emulator as it is now, by ADB (None: it isn't open,
        or doesn't answer). Only connected to: never started, set up,
        restarted or closed, whatever its settings."""
        from farmbot import bluestacks, open_now
        from farmbot.device import AdbDevice, DeviceError

        cfg = self.config.device
        if cfg.mode in EMULATORS:
            found = [c for c in open_now.open_choices() if open_now.open_farms({self.farm: cfg}, [c])]
            if not found or found[0].port is None:
                return None
            serial, adb = f"127.0.0.1:{found[0].port}", self._emulator_adb(found[0])
        else:
            serial = cfg.serial
            adb = bluestacks.adb_program(cfg, bluestacks.find_install() if cfg.adb_path in ("", "adb") else None)
        device = AdbDevice(serial, adb)
        try:
            device.connect()
            device.shell("echo", "ok")
        except DeviceError as exc:
            log.info("Read my army: %s doesn't answer (%s)", serial, exc)
            return None
        return device

    def _emulator_adb(self, choice) -> str:
        """The adb that comes with the emulator ``choice`` is in (the one the
        farm uses), or the configured one."""
        from farmbot import bluestacks, ldplayer, mumu

        cfg = self.config.device
        if choice.mode == "ldplayer":
            install = next((i for i in ldplayer.find_installs() if i.name == choice.install), None)
        elif choice.mode == "mumu":
            install = mumu.find_install()
        else:
            return bluestacks.adb_program(cfg, bluestacks.find_install())
        return str(install.adb) if install is not None and install.adb.is_file() else (cfg.adb_path or "adb")

    def _army_game(self):
        """The game on this farm's emulator as it is now, for reading the
        army while the farm is stopped (None: the emulator isn't open)."""
        from farmbot.game import Game
        from farmbot.vision import Vision

        device = self._army_device()
        if device is None:
            return None
        cfg = self.config.device
        game = Game(device, Vision(self.library(), self.config.bot.threshold), ui_scale=cfg.ui_scale,
                    window_scale=cfg.window_scale, picture_scales=cfg.picture_scales)
        game.package = cfg.package
        return game

    @staticmethod
    def _read_army_in(game, path: Path, profile: str = "", picture: np.ndarray | None = None) -> str | None:
        """My Army read and kept in ``path``, with the game on the village
        and, when the profile has a picture of its name, on that account
        (None), or what stopped it. Only the army window is tapped."""
        from datetime import date

        from farmbot import armydata, screens
        from farmbot.tasks import army as army_reading, clan

        if screens.identify(game) is not screens.Screen.HOME:
            return "Start the game on this account first"
        if picture is not None:
            seen = accounts.name_mask(game.screen)
            if seen is None or accounts.likeness(seen, picture) < accounts.SAME:
                return f"The game is on another account: switch it to {profile} first"
        if clan._open_army(game) is None:
            return "The army window didn't open: try again"
        try:
            read, space = army_reading.read_army(game)
        except army_reading.ArmyReadError as exc:
            return f"Couldn't read the army: {exc}"
        finally:
            clan._close_army(game)
        armydata.save(path, army=read, space=space, today=date.today())
        return None

    def _army_read(self, path: Path, profile: str, unchecked: bool, said: str | None) -> None:
        """A read done while the farm was stopped: shown, or why not
        (``unchecked``: the profile has no picture to tell its account by)."""
        from farmbot import armydata

        self.read_army_button.setEnabled(True)
        self._army_reading = False
        if said:
            log.warning("Read my army (profile %s): %s", profile or "-", said)  # (the notice goes in seconds)
            notice(InfoBarIcon.WARNING, "Army", said, duration=6000, parent=self)
            return
        self.read_army.discard(profile)  # (asked of a farm since stopped: read now)
        self._army_asked.discard(path)
        read = armydata.load(path).get("army")
        if not isinstance(read, list):
            return
        if (self.config.profiles.active or "") == profile:  # (another shown now: taken when it is again)
            self._army_seen[path] = (_stamp(path), read)
            self._take_army(read)
        if profile and unchecked:
            notice(InfoBarIcon.SUCCESS, "Army", f"Read and kept for profile {profile} (it has no name picture to "
                   "check the account by): share codes carry it now", duration=6000, parent=self)
        else:
            notice(InfoBarIcon.SUCCESS, "Army", "Read: share codes carry it now", duration=4000, parent=self)

    def _load_strategy(self, strategy) -> None:
        """A built-in strategy: its settings over the tab's as they are now."""
        from farmbot import strategies

        self._autosave()  # (the tab as shown; a mistake in it stays to be fixed)
        theirs = strategies.applied(self.config.attack, strategy)
        new = copy.deepcopy(self.config)
        for path in strategy.settings:  # (star_focus and the like too: not on the window, kept in the file)
            setattr(new.attack, path, copy.deepcopy(getattr(theirs, path)))
        if self._review_and_apply(f"Load \"{strategy.name}\"?", f'Loaded setup "{strategy.name}"', new):
            notice(InfoBarIcon.SUCCESS, f"\"{strategy.name}\" loaded", strategy.tip, duration=15000, parent=self)

    def _delete_setup(self) -> None:
        from farmbot import setups

        name = self.setup_name.text().strip()
        if name not in setups.load_all(self._setups_file()):
            return
        box = Confirm(f"Delete {name}?", "The setup is deleted for good. Your current settings stay as "
                         "they are.", self)
        if box.exec():
            try:
                setups.delete(self._setups_file(), name)
            except OSError as exc:  # (the file in use, or read-only)
                notice(InfoBarIcon.WARNING, "Not deleted", str(exc), duration=4000, parent=self)
                return
            self._show_setups()

    def _amounts_card(self, group, prefix: str, empty: str, tip: str, icon, title: str, help_text: str) -> None:
        """One card with an amount per resource (``prefix`` + gold/elixir/dark);
        ``tip``: each field's tooltip, with {name} for the resource's."""
        box = QWidget()
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)
        paths = []
        for kind, name in (("gold", "Gold"), ("elixir", "Elixir"), ("dark", "Dark elixir")):
            path = prefix + kind
            sign = IconWidget(icons.icon(kind, 28))
            sign.setFixedSize(20, 20)
            sign.setToolTip(name)
            edit = LineEdit()
            edit.setFixedWidth(118)
            edit.setAlignment(Qt.AlignRight)
            edit.setPlaceholderText(empty)
            edit.setToolTip(tip.format(name=name))
            self._bind(path, bind_line(with_commas(edit)))
            if paths:
                row.addSpacing(10)
            row.addWidget(sign)
            row.addWidget(edit)
            paths.append(path)
        card = self._card(group, paths[0], icon, title, help_text, box)
        for path in paths[1:]:
            self.cards[path] = card

    def _stop_amounts(self, group) -> None:
        """When to stop: a target per resource, on one card (empty: none)."""
        self._amounts_card(group, "bot.stop_at_", "no target",
                           "{name}: stop once you have this much (e.g. 8m). Empty: no target.",
                           FIF.ACCEPT, "When you have this much",
                           "Stop once every amount you filled in is reached (e.g. 8m gold for an upgrade). "
                           "Empty: no target.")

    def _start_amounts(self, group) -> None:
        """When upgrades may start: one card, a field per resource ("when
        full" while empty)."""
        self._amounts_card(group, "upgrade.start_", "when full",
                           "{name}: start upgrading at this amount (e.g. 4m). Empty: once it's full.",
                           FIF.SPEED_HIGH, "Start sooner",
                           "Start upgrading once a resource reaches an amount (e.g. 4m), so builders don't wait "
                           "for a full storage. Empty: when it's full.")

    # ------------------------------------------------------------ what to upgrade next (farmbot/advice.py)
    def _advice_panel(self, page: Page) -> None:
        card = SimpleCardWidget()
        layout = QVBoxLayout(card)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(8)
        top = QHBoxLayout()
        top.addWidget(StrongBodyLabel("Recommended next"))
        top.addStretch(1)
        self.advice_pick = PushButton(FIF.CHECKBOX, "Pick these for the bot")
        self.advice_pick.setToolTip("Adds the buildings and research named here to Only these buildings and "
                                    "Only this research below")
        self.advice_pick.clicked.connect(self._pick_advice)
        top.addWidget(self.advice_pick)
        layout.addLayout(top)
        self.advice_text = BodyLabel("")
        self.advice_text.setWordWrap(True)
        self.advice_text.setTextFormat(Qt.RichText)
        layout.addWidget(self.advice_text)
        self.advice_note = _muted(CaptionLabel(""))
        self.advice_note.setWordWrap(True)
        layout.addWidget(self.advice_note)
        page.add(card)
        self.advice = None
        self._show_advice(self.current_village())

    def _show_advice(self, village) -> None:
        if not hasattr(self, "advice_text"):
            return
        import time

        from farmbot import advice

        try:
            path = upgradable.path_for(self.village_file(self.config.profiles.active or None))
        except Exception:  # no farm folder yet
            log.debug("No Build list survey to read yet", exc_info=True)
            path = None
        found = advice.recommend(village, path, time.time(),
                                 research_wanted=tuple(self.config.upgrade.research_only or ()))
        self.advice = found
        lines = [f"<b>{html.escape(t.title)}</b><br><span style='color:{MUTED}'>{html.escape(t.why)}</span>"
                 for t in found.tips]
        self.advice_text.setText("<br><br>".join(lines) if lines else
                                 "Nothing stands out: every builder and the Laboratory are busy, and no "
                                 "building is behind the others." if village else "")
        self.advice_text.setVisible(bool(lines) or village is not None)
        self.advice_note.setText(found.note)
        self.advice_note.setVisible(bool(found.note))
        self.advice_pick.setEnabled(bool(found.picks or found.research))

    def _pick_advice(self) -> None:
        found = self.advice
        if found is None:
            return
        added = []
        for path, names in (("upgrade.only", found.picks), ("upgrade.research_only", found.research)):
            if names and path in self.bindings:
                have = list(self.bindings[path].get() or [])
                new = [n for n in names if n not in have]
                if new:
                    self.bindings[path].set(have + new)
                    added += new
        if found.picks and "upgrade.buildings" in self.bindings:
            self.bindings["upgrade.buildings"].set(True)
        if found.research and "upgrade.lab" in self.bindings:
            self.bindings["upgrade.lab"].set(True)
        self._changed()
        notice(InfoBarIcon.SUCCESS, "Picked for the bot", ", ".join(added) + " added below." if added else
               "They were picked already.", duration=4000, parent=self)

    def _picker(self, group, path: str, groups: dict[str, tuple[str, ...]], title: str, help_text: str,
                what: str, tiles: bool | Callable[[str], TogglePushButton] = False, counted: bool = False,
                empty: str = "", order_hint: str = "The first goes first. Drag to change it.",
                icon=FIF.CHECKBOX) -> Picks:
        """Things to pick, as chips, one group at a time (a tab each, saying
        how many are picked in it, and All and None), beside their order: a
        card that folds away, its header saying what's picked. ``what``:
        what they are ("buildings"), for the header. ``tiles``: each a
        :class:`LevelTile` (its level shown) rather than a plain chip, or
        what it makes for a name. ``counted``: each pick says how many go
        (see :class:`Picks`). ``empty``: what nothing picked means, if not
        "any of them". Switched off, the card is greyed out and folded away."""
        card = FoldCard(icon, title)
        card.viewLayout.setContentsMargins(48, 10, 24, 16)
        card.viewLayout.setSpacing(6)
        card.viewLayout.addWidget(_muted(_wrapping(CaptionLabel(help_text))))
        # The groups' tabs over it all (narrow windows: the chips beside the order still fit).
        # Too wide for the card (six heroes in a small window), each tab says only its last
        # word ("King"), and All and None go on a row of their own under the tabs.
        head = QHBoxLayout()
        head.setContentsMargins(0, 6, 0, 0)
        tabs = SegmentedWidget()
        head.addWidget(tabs)
        head.addStretch(1)
        pair_box = QWidget()
        pair_row = QHBoxLayout(pair_box)
        pair_row.setContentsMargins(0, 0, 0, 0)
        pair = []
        for label in ("All", "None"):
            b = TransparentPushButton(label)
            b.setFixedHeight(28)
            b.setToolTip(f"{label} of this group")
            pair_row.addWidget(b)
            pair.append(b)
        head.addWidget(pair_box)
        card.viewLayout.addLayout(head)
        under = QHBoxLayout()  # (All and None, when they don't fit beside the tabs)
        under.setContentsMargins(0, 0, 0, 0)
        under.addStretch(1)
        card.viewLayout.addLayout(under)
        short = {h: h.split()[-1] for h in groups}
        if len(set(short.values())) < len(short):  # (two would read the same)
            short = {h: h for h in groups}
        narrow = {"tabs": False, "pair": False}
        columns = QHBoxLayout()
        columns.setContentsMargins(0, 4, 0, 0)
        columns.setSpacing(20)
        left = QVBoxLayout()
        left.setSpacing(10)
        columns.addLayout(left, 1)
        card.viewLayout.addLayout(columns)
        pages: dict[str, QWidget] = {}
        flows: dict[str, FlowLayout] = {}
        for heading in groups:
            chips = QWidget()
            flow = FlowLayout(chips, needAni=False)
            flow.setContentsMargins(0, 0, 0, 0)
            flow.setHorizontalSpacing(6)
            flow.setVerticalSpacing(6)
            left.addWidget(chips)
            pages[heading] = chips
            flows[heading] = flow
        left.addStretch(1)

        def make_chips() -> None:
            """The chips, a hundred or so: made when the card first opens (it's
            closed until then), as making them held the tab up for most of a second."""
            made: dict[str, TogglePushButton] = {}
            for heading, names in groups.items():
                for name in names:
                    if callable(tiles):
                        b = tiles(name)
                    elif tiles:
                        b = LevelTile(name)
                    else:
                        b = toggle_button(name)
                        b.setFixedHeight(30)
                    flows[heading].addWidget(b)
                    made[name] = b
            picks.add_buttons(made)
            show_only(only["names"])
        shown = {"group": next(iter(groups))}
        only: dict[str, set[str] | None] = {"names": None}
        # The order, beside the chips: seen while picking.
        panel = SimpleCardWidget()
        panel.setFixedWidth(290 if counted else 250)  # (room for each row's count)
        right = QVBoxLayout(panel)
        right.setContentsMargins(12, 10, 12, 12)
        right.setSpacing(4)
        right.addWidget(StrongBodyLabel("Order"))
        right.addWidget(_muted(_wrapping(CaptionLabel(order_hint))))
        order = ListWidget()
        order.setDragDropMode(ListWidget.InternalMove)
        right.addWidget(order)
        none_yet = _muted(_wrapping(CaptionLabel(f"{empty}." if empty else f"Nothing picked yet: any of the {what}.")))
        right.addWidget(none_yet)
        right.addStretch(1)
        columns.addWidget(panel, 0, Qt.AlignTop)

        def fit() -> None:
            if card.isExpand:
                card._adjustViewSize()
                _relayout_group(group)

        def resized() -> None:
            none_yet.setVisible(order.isHidden())
            fit()

        # Once the order's new height is laid out, the card again: measured as the order
        # changes, it was a row short and the order's last row was cut off at its bottom.
        _on_resize(panel, fit)

        def show_group(heading: str) -> None:
            shown["group"] = heading
            for name, chips in pages.items():
                chips.setVisible(name == heading)
            resized()

        picks = Picks({}, order, resized, known=[n for names in groups.values() for n in names], counted=counted)
        picks.card = card

        def show_only(names: set[str] | None) -> None:
            """Only these picks' chips shown (None: all), and only the groups
            with one of them: what the player hasn't unlocked (a hero not
            had, a troop not yet researched) isn't offered."""
            only["names"] = None if names is None else set(names)
            picks.hidden = set() if names is None else {n for n in picks.known if n not in names}
            # Each group's flow holds only its shown chips (a hidden one in it would leave a gap).
            for heading, names_ in groups.items():
                flow = flows[heading]
                while flow.count():
                    flow.takeAt(0)
                for name in names_:
                    b = picks.buttons.get(name)
                    if b is not None:
                        b.setVisible(name not in picks.hidden)
                        if name not in picks.hidden:
                            flow.addWidget(b)
            open_ = [h for h, ns in groups.items() if any(n not in picks.hidden for n in ns)]
            for heading in groups:
                tabs.items[heading].setVisible(heading in open_)
            if open_ and shown["group"] not in open_:
                tabs.setCurrentItem(open_[0])
            show_group(shown["group"] if shown["group"] in open_ or not open_ else open_[0])
            for flow in flows.values():
                flow.invalidate()
            counted()  # (fewer tabs shown may fit at full length)

        picks.show_only = show_only
        card.fill = make_chips
        self.fill_later.append(card)

        def labelled() -> None:
            chosen = set(picks.names())
            for heading, names in groups.items():
                n = len(chosen.intersection(names))
                label = short[heading] if narrow["tabs"] else heading
                tabs.items[heading].setText(f"{label} ({n})" if n else label)
                tabs.items[heading].setToolTip(heading if label != heading else "")

        def counted() -> None:
            """The tabs' labels (each saying how many are picked in it), as
            short as the card's width needs, and All and None beside them or under."""
            margins = card.viewLayout.contentsMargins()
            room = card.width() - margins.left() - margins.right()
            if room <= 0:
                labelled()
                return
            # One step as the window narrows: the tabs shorten while All and None stay beside
            # them; only if even short tabs don't leave room do All and None go under them.
            beside = 12 + pair_box.sizeHint().width()
            for want in (False, True):
                narrow["tabs"] = want
                labelled()
                if tabs.sizeHint().width() + beside <= room:
                    break
            wrap = tabs.sizeHint().width() + beside > room
            if wrap != narrow["pair"]:
                narrow["pair"] = wrap
                (under if wrap else head).addWidget(pair_box)
                fit()

        last_width = {"w": -1}

        def resized_card() -> None:
            """A new width: the labels for it, then the card's height once the chips have
            rewrapped (narrower, they take more rows: the last ones were cut off). Not on
            its height: that changes every frame as it opens and closes."""
            if card.width() == last_width["w"]:
                return
            last_width["w"] = card.width()
            counted()
            QTimer.singleShot(0, fit)

        _on_resize(card, resized_card)
        for heading in groups:
            tabs.addItem(heading, heading, lambda _=False, h=heading: show_group(h))  # (the click passes True first)  # (the click passes True first)
        tabs.setCurrentItem(shown["group"])
        show_group(shown["group"])
        for b, on in zip(pair, (True, False)):
            b.clicked.connect(lambda _=False, on=on: picks.pick(groups[shown["group"]], on))
        picks.callbacks.append(counted)
        binding = picks.binding
        binding.widgets.extend([*pair, tabs])
        picks.extra.extend(pair)
        binding.after_set(counted)

        def summary(names: list[str]) -> str:
            if not names:
                return f"None picked: {empty[0].lower() + empty[1:]}" if empty else f"None picked: any of the {what}"
            if counted:  # entries: "1 Super Wizard" → "Super Wizard (1 at most)"
                from farmbot.castle import parse_entry

                said = []
                for entry in names[:4]:
                    name, count = parse_entry(entry) or (entry, None)
                    said.append(name if count is None else f"{name} ({count} at most)")
                more = f" and {len(names) - 4} more" if len(names) > 4 else ""
                return f"{len(names)} picked, first to last: {', '.join(said)}{more}"
            open_ = [n for n in names if n not in picks.done]
            if not open_:
                return f"{len(names)} picked, with nothing left to upgrade of them for now: none upgraded"
            listed = ", ".join(f"{i}. {n}" for i, n in enumerate(names[:4], 1))
            more = f" and {len(names) - 4} more" if len(names) > 4 else ""
            gone = f" ({len(names) - len(open_)} with nothing left)" if len(open_) < len(names) else ""
            return f"{len(names)} picked, first to last: {listed}{more}{gone}"

        wrapped = _summarised(binding, card.card, summary=summary)

        def enable(on: bool) -> None:
            """Off (its kind of upgrade, or upgrades, switched off): greyed
            out and folded, the arrow too; back as it was once on again."""
            picks.enable(on)
            if not on and card.isExpand:
                card.setExpand(False)
            card.setEnabled(on)

        wrapped._enable = enable
        self._bind(path, wrapped)
        _add_expanding(group, card)
        picks.on_done.append(lambda: card.card.setContent(summary(picks.names())))
        return picks

    def _builders(self, group, path: str, help_text: str) -> Card:
        """How many builders upgrades may keep busy: a slider up to the
        village's builders, shown once the village data says how many there
        are. All but one (0, kept as 0 so it follows a new hut) by default."""
        from farmbot.tasks.upgrade import builder_limit

        slider = Slider(Qt.Horizontal)
        slider.setFixedWidth(180)
        shown = StrongBodyLabel("")
        shown.setFixedWidth(90)
        state = {"value": 0, "total": 0}

        def show() -> None:
            total = state["total"]
            if not total:
                return
            slider.blockSignals(True)  # (a new range isn't a change of the setting)
            slider.setRange(0, total)  # (from 0: "1 of 2" sits midway, not at the very start)
            slider.setValue(builder_limit(total, state["value"]))
            slider.blockSignals(False)
            shown.setText(f"{slider.value()} of {total}")

        def moved(v: int) -> None:
            total = state["total"]
            if total:
                state["value"] = 0 if v == builder_limit(total, 0) else v or NO_BUILDERS
                shown.setText(f"{v} of {total}")

        def set_value(v) -> None:
            state["value"] = int(v or 0)
            show()

        def set_total(total: int) -> None:
            state["total"] = total
            show()
            choice = total > 1  # (one builder: nothing to choose)
            if card.isVisibleTo(card.parentWidget()) != choice:
                card.setVisible(choice)
                group = card.parentWidget()
                while group is not None and not isinstance(group, SettingCardGroup):
                    group = group.parentWidget()
                _relayout_soon(group)

        slider.valueChanged.connect(moved)  # (before the window's own handler: the value is set first)
        _OffFader(slider, shown)  # greyed out while what it depends on is off
        self._bind(path, Binding(lambda: state["value"], set_value, slider.valueChanged.connect, [slider, shown]))
        card = self._card(group, path, FIF.PEOPLE, "Builders to use", help_text, slider, shown)
        card.set_total = set_total
        card.setVisible(False)  # until the village data is read
        return card

    def _clan_tab(self, page: Page) -> None:
        from farmbot.units import SIEGE_MACHINES, SPELLS, TROOPS

        donate = page.add(SettingCardGroup("Donations"))
        self.switch(donate, "clan.donate", FIF.SHARE, "Donate to requests",
                    "Fills every open request in clan chat. Units cost elixir or dark elixir, never gems.")
        self.number_range(donate, "clan.donate_every_min", "clan.donate_every_max", FIF.DATE_TIME,
                          "Look for requests every", "Minutes, picked at random each time. With attacking off, "
                          "it waits in the village in between. 0 to 0 = every round.", "min")
        self.switch(donate, "clan.idle_actions", FIF.VIEW, "Look around while waiting",
                    "With attacking off, now and then opens and closes a menu, as a person passing time does.")
        self.depends("clan.donate", "clan.donate_every_min", "clan.donate_every_max", "clan.idle_actions")
        self.depends("search.maintain_only", "clan.idle_actions")
        # What to give: one army for every request, or one for each Clan Castle level
        # (troops, spells and siege machines alike, either way).
        self.segments(donate, "clan.donate_by", FIF.LIBRARY, "What to give",
                      "Same to everyone: one army for every request. By Clan Castle level: an army for each "
                      "level, the requester's read from the room its request shows.",
                      {"same": "Same to everyone", "level": "By Clan Castle level"}, width=150)
        names = [u.name for u in TROOPS]
        dark, supers = names.index("Minion"), names.index("Super Barbarian")
        units = {"Troops": TROOPS[:dark], "Dark troops": TROOPS[dark:supers], "Super troops": TROOPS[supers:],
                 "Spells": SPELLS, "Siege": SIEGE_MACHINES}
        space = {u.name: f"{u.housing} space" for kind in units.values() for u in kind}
        army = self._picker(
            donate, "clan.donate_army", {h: tuple(u.name for u in us) for h, us in units.items()},
            "The army", "Click the units to give, in order. Ones the request doesn't want or that "
                        "don't fit are skipped.", "units", tiles=lambda name: UnitTile(name, space[name]),
            counted=True,
            empty="Only what Fill the rest gives, if it's on",
            order_hint="The first goes first: drag to change it. Each gives all that fit, or one at most (click).",
            icon=FIF.PEOPLE)
        # By level: a set army for each Clan Castle level.
        from farmbot.castle import CASTLES

        card = FoldCard(FIF.LIBRARY, "Armies by Clan Castle level")
        card.viewLayout.setContentsMargins(48, 8, 24, 16)
        card.viewLayout.setSpacing(8)
        card.viewLayout.addWidget(_muted(_wrapping(CaptionLabel(
            "Each request gets the army of the requester's Clan Castle level, the first given first. A unit "
            "the request doesn't ask for, isn't boosted (a super troop) or doesn't fit is passed over."))))
        levels = CastleArmies(CASTLES, units)
        card.viewLayout.addWidget(levels)

        def fit() -> None:
            if card.isExpand:
                card._adjustViewSize()
                _relayout_group(donate)

        levels.resized = lambda: QTimer.singleShot(0, fit)
        card_width = {"w": -1}

        def new_width() -> None:
            # (a new width rewraps the level buttons; not its height, which changes every frame as it opens)
            if card.width() != card_width["w"]:
                card_width["w"] = card.width()
                QTimer.singleShot(0, fit)

        _on_resize(card, new_width)
        self.preset_error = CaptionLabel("")
        tint(self.preset_error, WARN)
        card.viewLayout.addWidget(self.preset_error)

        def level_summary(*_) -> None:
            n = sum(bool(e.strip()) for e in levels.get().values())
            card.card.setContent(f"An army set for {n} of {len(CASTLES)} levels" if n else "No armies set")

        presets = levels.binding()
        presets.connect(level_summary)
        presets.after_set(level_summary)
        self._bind("clan.donate_presets", presets)
        _add_expanding(donate, card)
        by =self.bindings["clan.donate_by"]

        def show_mode(*_) -> None:
            """Only the chosen way's card: the other keeps its army, for switching back."""
            same = by.get() == "same"
            if army.card.isHidden() == same or card.isHidden() != same:
                army.card.setVisible(same)
                card.setVisible(not same)
                _relayout_soon(donate)

        by.connect(show_mode)
        by.after_set(show_mode)
        show_mode()
        self.switch(donate, "clan.donate_fill", FIF.ADD, "Fill the rest",
                    "After the army, fills the space left with the biggest troops that still fit.")
        # The lists stay usable with donating off, so the choice can be made first.
        self.depends("clan.donate", "clan.donate_fill")

        request = page.add(SettingCardGroup("Requests"))
        self.switch(request, "clan.request_troops", FIF.SEND, "Request Clan Castle troops",
                    "Asks the clan for troops, then again as soon as the game lets you.")
        self.number(request, "clan.request_every_minutes", FIF.DATE_TIME, "If the timer can't be read",
                    "Minutes to wait between requests.", "min")
        self.switch(request, "clan.empty_castle", FIF.DELETE, "Empty the Clan Castle to request again",
                    "Empties the Clan Castle before each request, so it can be filled again. "
                    "What's removed is gone.")
        self.depends("clan.request_troops", "clan.request_every_minutes", "clan.empty_castle")
        self._note(page, self._template_note("Donating", "Requesting troops", "Emptying the Clan Castle"))

        games = page.add(badged(SettingCardGroup("Clan Games")))
        self.switch(games, "clan_games.enabled", Glyph.TROPHY, "Play the Clan Games",
                    "Starts the best Clan Games challenge the bot can play between rounds, up to your score goal.")
        self.segments(games, "clan_games.goal", FIF.FLAG, "Play up to",
                      "The score to stop at. 4,000 is the tier with the bonus reward, where many players stop; "
                      "10,000 is the most a player can earn.", {"4000": "4,000", "10000": "10,000"}, width=80)
        stuck = MoreCard("Challenges it can't do", "Trade them in, clear them out, or trash a stuck one")
        self.switch(stuck, "clan_games.trade_in", FIF.SYNC, "Trade in a challenge it can't do",
                    "If no challenge on the board can be played, starts the lowest one and trashes it (free, but "
                    "no challenge can start for 10 minutes) so a new one comes in.")
        self.switch(stuck, "clan_games.clear_out", FIF.DELETE, "Clear out challenges it can't do",
                    "Trades in a challenge the bot can't do when the board runs low. Needs \"Trade in\" on.")
        self.segments(stuck, "clan_games.stuck_after", FIF.HISTORY, "Trash a stuck challenge after",
                      "Trashes a challenge with no progress after this many battles. Needs \"Trade in\" on.",
                      {"0": "Never", "3": "3 battles", "5": "5 battles"}, width=90)
        _add_expanding(games, stuck)
        self.depends("clan_games.trade_in", "clan_games.clear_out", "clan_games.stuck_after")
        self.switch(games, "clan_games.fight_on", Glyph.SWORDS, "Fight on for the challenge",
                    "During a stars or buildings challenge, battles are fought to the end.")
        self.switch(games, "clan_games.rewards", FIF.CERTIFICATE, "Pick the rewards",
                    "Once the games end, picks a reward in each tier you reached: magic items first, then gems, "
                    "then the rest. New: check the picks in the game.")
        self.depends("clan_games.enabled", "clan_games.goal", "clan_games.trade_in", "clan_games.clear_out", "clan_games.stuck_after", "clan_games.fight_on", "clan_games.rewards")
        self._note(page, self._template_note(catalog.CLAN_GAMES))

    def _wars_tab(self, page: Page) -> None:
        war = page.add(badged(SettingCardGroup("Clan wars")))
        self.switch(war, "war.enabled", Glyph.SWORDS, "Make your war attacks",
                    "As soon as battle day starts, each war attack you have left is made and fought for stars: "
                    "the battle is never left early over loot. The army trained is used.")
        self.segments(war, "war.target", FIF.PIN, "Which base",
                      "Recommended: the base the game marks \"Recommended target\" for you (about your own "
                      "strength; the game doesn't show which base is your mirror), then the nearest to it. "
                      "Bottom: from the bottom of the war map up. Most stars: the base where an attack is likely to "
                      "add the most stars (fewer above the recommended target, more below it, less the stars "
                      "already taken); \"Attack bases with at most\" doesn't apply to it.",
                      {"mirror": "Recommended", "bottom": "Bottom", "gain": "Most stars"}, width=120)
        self.stars(war, "war.max_stars", FIF.FEEDBACK, "Attack bases with at most",
                   "0: only bases nobody took a star from yet. 1 or 2: bases with that many stars or fewer "
                   "may be attacked again. 3: any base.")
        self.segments(war, "war.strategy", FIF.ROBOT, "How to attack",
                      "Attack tab: the farming settings. Built-in strategy: the war strategy for your Town Hall.",
                      {"off": "Attack tab", "auto": "Built-in strategy"}, width=140)
        self.text(war, "war.recipe", FIF.PEOPLE, "War army recipe",
                  "Saved recipe to switch to before a clan war attack. Empty keeps your normal army.", 200)
        self.depends("war.enabled", "war.target", "war.max_stars", "war.strategy", "war.recipe")
        self._note(page, self._template_note(catalog.WAR))

    def _raid_weekend_tab(self, page: Page) -> None:
        raids = page.add(badged(SettingCardGroup("Clan Capital raids")))
        self.switch(raids, "capital.raid", Glyph.CASTLE, "Raid the Clan Capital on Raid Weekends",
                    "Friday to Monday (07:00 UTC): every raid attack, with the full capital army set in the game. "
                    "Never spends Capital Gold.")
        self.segments(raids, "capital.district_order", FIF.PIN, "Which district first",
                      "Most destroyed: the open district nearest to falling, by the map's %; finishing one "
                      "earns a bonus attack. Most stars: by stars alone.",
                      {"destroyed": "Most destroyed", "stars": "Most stars"}, width=130)
        tuning = MoreCard("Heals and spells", "When heals go down, and where spells land")
        self.number(tuning, "capital.miner_heal_at", FIF.HEART, "Heal Super Miners at",
                    "Heals go just ahead of the miners every 17 s from 25 s in; the first sooner once one "
                    "falls under this.", "%")
        self.number(tuning, "capital.fortress_heal_at", FIF.HEART, "Heal Flying Fortresses at",
                    "A heal goes on the fortresses once one falls under this.", "%")
        self.switch(tuning, "capital.late_heal", FIF.HEART, "Late heal for Flying Fortresses",
                    "A heal still unused 45 s in goes on the first fortress under 85%, rather than never.")
        self.number(tuning, "capital.heal_lead", FIF.HEART, "Lead the fortresses' heal by",
                    "The heal lands where the fortresses are heading this many seconds later. 0: on them.", "s")
        self.switch(tuning, "capital.spells_near_drop", Glyph.CASTLE, "Skeleton spell near the troops",
                    "On the buildings within reach of where the troops went down, so the skeletons fight "
                    "alongside them. Off: the most packed buildings anywhere in view.")
        self.switch(tuning, "capital.lightning_near_drop", Glyph.CASTLE, "Lightning near the troops",
                    "On the buildings within reach of where the troops went down when there are any. "
                    "Off: the most packed buildings anywhere in view.")
        _add_expanding(raids, tuning)
        self.depends("capital.raid", "capital.miner_heal_at", "capital.fortress_heal_at",
                     "capital.district_order", "capital.late_heal", "capital.heal_lead",
                     "capital.spells_near_drop", "capital.lightning_near_drop")
        self._note(page, self._template_note(catalog.CAPITAL))

    def _has_unit_picture(self, name: str) -> bool:
        from farmbot.units import slug

        return (Path(self.config.bot.templates) / "donate" / f"{slug(name)}.png").is_file()

    def _builder_base(self) -> TabbedPage:
        page = TabbedPage("builder_base", "Builder base", "Builder battles: pick Builder base under What to farm on the Dashboard "
                          "to play them. An all Night Witch army works best.")
        page.tab("attacking", "Attacking", build=self._builder_attack_tab)
        page.tab("village", "Village", build=self._builder_village_tab)
        page.tab("upgrades", "Upgrades", "Upgrades and walls, in the order under What to upgrade first (walls last by default).",
                 _all(self._builder_upgrades_tab, self._builder_walls_tab))
        return page

    def _builder_attack_tab(self, page: Page) -> None:
        deploy = page.add(SettingCardGroup("Deploying"))
        corner = self.segments(deploy, "builder.corner", FIF.MOVE, "Go in from",
                               "Auto picks the map corner farthest from the enemy buildings.",
                               {"auto": "Auto", "left": "Left", "top": "Top", "right": "Right"}, width=80)
        corner.controls[0].setLayoutDirection(Qt.LayoutDirection.LeftToRight)  # Left, Top, Right as on the map
        self.switch(deploy, "builder.use_hero", Glyph.CROWN, "Hero goes first", "Off: troops only.")
        self.segments(deploy, "builder.first_hero", Glyph.CROWN, "First hero",
                      "The hero for the first base. Keep: whichever is set in the game.",
                      {"any": "Keep", "machine": "Battle Machine", "copter": "Battle Copter"}, width=120)
        more = MoreCard("Hero swap and troop timing", "Swapping a hurt hero, and how quickly troops follow")
        self.switch(more, "builder.switch_hero", FIF.ROTATE, "Switch hero when hurt",
                    "Before a base, swaps to your other builder hero if this one's health is low.")
        self.number(more, "builder.switch_below", FIF.HEART,
                    "Switch below", "Hero health that triggers the swap.", "%")
        self.number(more, "builder.troop_delay", FIF.STOP_WATCH, "Troops follow after",
                    "Seconds after the hero lands.", "s")
        self.speed(more, "builder.troop_speed", FIF.SPEED_HIGH, "Troop speed",
                   "How quickly the troops go down, one after another.")
        _add_expanding(deploy, more)
        self.depends("builder.use_hero", "builder.troop_delay", "builder.first_hero", "builder.switch_hero")
        self.depends("builder.switch_hero", "builder.switch_below")

        abilities = page.add(SettingCardGroup("Abilities"))
        self.switch(abilities, "builder.hero_ability", Glyph.BOLT, "Hero ability",
                    "Fired whenever the three charge bars over its card are full (and by the game when it's "
                    "about to die).")
        self.switch(abilities, "builder.troop_abilities", Glyph.BOLT, "Troop abilities",
                    "Taps the cards of troops still on the field, a few at a time.")
        timing = MoreCard("Ability timing", "A fallback for the hero, and the pace of troop taps")
        self.number(timing, "builder.hero_ability_after", FIF.STOP_WATCH, "If the bars can't be seen",
                    "Fires the hero's ability once this many seconds after the hero lands instead.", "s")
        self.depends("builder.hero_ability", "builder.hero_ability_after")
        self.number(timing, "builder.ability_delay", FIF.STOP_WATCH, "Between taps",
                    "Seconds from one round of troop ability taps to the next.", "s")
        self.number(timing, "builder.ability_batch", FIF.ALBUM, "Cards per tap",
                    "How many troop cards are tapped together.")
        _add_expanding(abilities, timing)
        self.depends("builder.troop_abilities", "builder.ability_delay", "builder.ability_batch")

        battle = page.add(SettingCardGroup("Battle"))
        self.switch(battle, "builder.speed_up", Glyph.FAST, "Play battles at 4x",
                    "Presses the 1x button whenever it shows.")
        self.switch(battle, "builder.second_base", FIF.SYNC, "Attack the second base too",
                    "Off: ends the battle once the first base falls, a minute sooner (the second base's stars are given up).")
        self.number(battle, "builder.stage_delay", FIF.STOP_WATCH, "Wait before the second base",
                    "Seconds after the first base falls, while the second loads.", "s")
        self.depends("builder.second_base", "builder.stage_delay")
        self.number(battle, "builder.end_at_damage", FIF.COMPLETED, "End at this damage",
                    "Overall Damage of both bases together (up to 200%) to end at; what's earned is kept. 0: off.",
                    "%")
        self.number(battle, "builder.end_at_stars", Glyph.TROPHY, "End at this many stars",
                    "Stars to end at: up to 3 a base, 6 in all. 0: off.")

    def _builder_village_tab(self, page: Page) -> None:
        loot = page.add(SettingCardGroup("Collecting"))
        self.switch(loot, "builder.collect_resources", Glyph.COLLECT,
                    "Collect the gold mines, elixir collectors and gem mine",
                    "Looks over both bases, so it takes a trip to the second base and back.")
        self.number(loot, "builder.collect_minutes", FIF.DATE_TIME, "Collect every",
                    "Time since the last collection. 0 = before each battle. Always the first battle after Start.",
                    "min")
        self.depends("builder.collect_resources", "builder.collect_minutes")
        self.switch(loot, "builder.collect_cart", FIF.SHOPPING_CART, "Collect the elixir cart",
                    "The cart by the dock that holds your defense rewards.")
        self.number_range(loot, "builder.cart_every_min", "builder.cart_every_max", FIF.DATE_TIME, "Collect it every",
                          "A random number of battles in this range each time.",
                          "battles")
        self.depends("builder.collect_cart", "builder.cart_every_min", "builder.cart_every_max")
        self.switch(loot, "builder.clock_tower", FIF.SPEED_HIGH, "Use the Clock Tower's free boost",
                    "Whenever its clock shows (once a day). Never the Boost that uses a magic item.")
        self.switch(loot, "builder.remove_obstacles", FIF.BROOM, "Remove obstacles",
                    "Once a day, on both bases: trees, roots and ponds, paid with gold or elixir above the "
                    "walls' reserves. Never gems.")

        self._storage_group(page, "builder")

    def _builder_upgrades_tab(self, page: Page) -> None:
        ups = page.add(SettingCardGroup("Upgrades"))
        self.switch(ups, "builder.upgrade", FIF.UP, "Upgrade automatically",
                    UPGRADE_HELP)
        self.priority(ups, "builder.upgrade_order", "What to upgrade first",
                      ORDER_HELP,
                      {"research": ("builder.upgrade_lab", FIF.EDUCATION, "Research", ("elixir",)),
                       "hero": ("builder.upgrade_heroes", Glyph.CROWN, "Heroes", ("elixir",)),
                       "building": ("builder.upgrade_buildings", FIF.HOME, "Buildings", ("gold", "elixir")),
                       "walls": ("builder.walls", FIF.TILES, "Walls", ("gold", "elixir"))},
                      mirrored=("walls",))
        from farmbot.tasks.row_names import BUILDER_BUILDINGS, BUILDER_RESEARCH

        self.switch(ups, "builder.bob_rush", Glyph.TROPHY, "6th Builder (B.O.B) rush",
                    "Automatically prioritizes Builder Hall 9, B.O.B Control, Multi Mortar, Mega Tesla, heroes, and lab steps.")
        self.segments(ups, "builder.upgrade_first", FIF.PIN, "Buildings: this kind first",
                      FIRST_HELP,
                      {"none": "Any", "defense": "Defenses", "resource": "Resources", "army": "Army"}, width=90)
        self.pickers["builder.upgrade_only"] = self._picker(
            ups, "builder.upgrade_only", {"Buildings": BUILDER_BUILDINGS}, "Only these builder buildings",
            "Only upgrade these Builder Base buildings, in this order. Empty picks any.", "buildings")
        self.pickers["builder.upgrade_research_only"] = self._picker(
            ups, "builder.upgrade_research_only", {"Research": BUILDER_RESEARCH}, "Only this builder research",
            "Only research these Builder Base troops, in this order. Empty picks any.", "troops", tiles=True)
        self.switch(ups, "builder.upgrade_new_buildings", FIF.ADD, "Build new builder buildings",
                    "Places unlocked Builder Base buildings before upgrading existing ones.")
        self.switch(ups, "builder.upgrade_hall", FIF.HOME_FILL, "Upgrade the Builder Hall",
                    "Upgrades the Builder Hall once storages allow.")
        self.switch(ups, "builder.toward_bob", FIF.PEOPLE, "Work toward B.O.B",
                    "Upgrades what B.O.B, the home village's 6th builder, still needs first: B.O.B Control, a "
                    "defense to level 9, a troop to 18, heroes to 45 levels together (heroes even if they're off "
                    "above). Gear Ups are yours to do. Nothing changes once B.O.B is unlocked.")
        self.builder_builders_card = self._builders(
            ups, "builder.upgrade_builders", "Builder base builders upgrades may keep busy; the rest stay free. "
                                             "Default: all but one.")
        self.depends("builder.upgrade", "builder.bob_rush", "builder.upgrade_order", "builder.upgrade_heroes",
                     "builder.upgrade_lab", "builder.upgrade_buildings", "builder.upgrade_first",
                     "builder.upgrade_only", "builder.upgrade_research_only", "builder.upgrade_new_buildings",
                     "builder.upgrade_hall", "builder.toward_bob", "builder.upgrade_builders")
        self.depends("builder.upgrade_buildings", "builder.upgrade_only")
        self.depends("builder.upgrade_lab", "builder.upgrade_research_only")

    def _builder_walls_tab(self, page: Page) -> None:
        walls = page.add(SettingCardGroup("Walls"))
        self.switch(walls, "builder.walls", FIF.TILES, "Upgrade walls with spare loot",
                    "Before each battle, as many of the cheapest walls as the spare loot covers. Off by default: "
                    "it spends loot.")
        self.segments(walls, "builder.walls_use", FIF.TAG, "Pay with", "Which resource may go on walls.",
                      {"gold": "Gold", "elixir": "Elixir", "both": "Either"}, width=90)
        self.share(walls, "builder.walls_keep_gold", icons.icon("gold", 28), "Keep this much gold",
                   "A share of your gold storages; walls get only what's above it.",
                   "storage.builder_gold", "gold")
        self.share(walls, "builder.walls_keep_elixir", icons.icon("elixir", 28), "Keep this much elixir",
                   "A share of your elixir storages; walls get only what's above it.",
                   "storage.builder_elixir", "elixir")
        self.depends("builder.walls", "builder.walls_use", "builder.walls_keep_gold", "builder.walls_keep_elixir")
        self._note(page, self._template_note("Builder base upgrades", "Upgrades"))

    HABIT_ICONS = {"tap_spread": "MOVE", "tap_hold": "STOP_WATCH", "waits": "HISTORY", "swipes": "SCROLL",
                   "curved_swipes": "SCROLL", "chore_order": "ROTATE", "odd_hours": "DATE_TIME",
                   "battle_rhythm": "MUSIC", "look_at_bases": "VIEW", "result_pause": "STARS",
                   "end_spread": "STOP_WATCH", "scout_look": "ZOOM", "fatigue": "HISTORY",
                   "offline_breaks": "POWER_BUTTON", "uneven_days": "CALENDAR", "distracted": "CAFE",
                   "browse": "VIEW", "near_misses": "FILTER", "few_sides": "TILES",
                   "hold_deploy": "FINGERPRINT"}

    def _when_to_play_page(self) -> Page:
        page = Page("when_to_play", "When to play", "The hours it may play, its breaks, and when it stops by itself.")
        self._when_to_play(page)
        return page

    def _like_a_person_page(self) -> TabbedPage:
        page = TabbedPage("like_a_person", "Like a person", "How much like a person it plays.")
        self.habit_cards: dict[str, Card] = {}
        page.tab("person", "Overview", "Small habits that make it tap, wait and fight less like a machine. "
                 "Each one is a switch: turn on the ones you want. Most cost a little time; the tables show how "
                 "much.", self._like_a_person)
        for key, label, title in (("touch", "Taps & swipes", "Taps, waits and swipes"),
                                  ("village", "Village habits", "Village"), ("battle", "Battle habits", "Battles")):
            page.tab(key, label, build=lambda tab, group=key, title=title: self._habits(tab, group, title))
        return page

    def _like_a_person(self, page: Page) -> None:
        top = page.add(SettingCardGroup("Like a person"))
        self.switch(top, "human.enabled", FIF.FINGERPRINT, "Play like a person",
                    "Off: every habit (on the next three tabs) is off, and it plays the same way every time, as fast "
                    "as it can.")
        # A round's time, part by part: without the habits, what the ones on
        # add, and with them; for each village.
        self.human_tables: dict[str, dict[str, tuple[QLabel, QLabel, QLabel, QLabel]]] = {}
        self.human_notes: dict[str, QLabel] = {}
        self._timings: Timings | None = None
        for village, name in (("home", "Home village: one round"), ("builder", "Builder base: one round")):
            card = SimpleCardWidget()
            grid = QGridLayout(card)
            grid.setContentsMargins(20, 14, 20, 14)
            grid.setHorizontalSpacing(24)
            grid.setVerticalSpacing(6)
            grid.addWidget(StrongBodyLabel(name), 0, 0)
            for col, head in enumerate(("Without habits", "Added", "With these"), start=1):
                label = CaptionLabel(head)
                tint(label, MUTED)
                grid.addWidget(label, 0, col, Qt.AlignRight)
            rows = {}
            for r, phase in enumerate([*timings_phases(village), "total"], start=1):
                kind = StrongBodyLabel if phase == "total" else BodyLabel
                cells = tuple(kind("") for _ in range(4))
                for col, cell in enumerate(cells):
                    grid.addWidget(cell, r, col, Qt.AlignLeft if col == 0 else Qt.AlignRight)
                rows[phase] = cells
            note = CaptionLabel("")
            note.setWordWrap(True)
            tint(note, MUTED)
            grid.addWidget(note, len(rows) + 1, 0, 1, 4)
            grid.setColumnStretch(0, 1)
            self.human_tables[village] = rows
            self.human_notes[village] = note
            page.add(card)

    def _habits(self, page: Page, group: str, title: str) -> None:
        """One group of the Like a person habits: a switch each."""
        box = page.add(SettingCardGroup(title))
        habits = [h for h in HABITS if h.group == group]
        for habit in habits:
            name = self.HABIT_ICONS.get(habit.key, "PEOPLE")
            icon = Glyph[name] if name in Glyph.__members__ else getattr(FIF, name, FIF.PEOPLE)
            self.habit_cards[habit.key] = self.switch(box, f"human.{habit.key}", icon, habit.title, habit.text)
        self.depends("human.enabled", *(f"human.{h.key}" for h in habits))
        if any(h.key == "odd_hours" for h in habits):
            self.depends("schedule.enabled", "human.odd_hours")  # (it shifts the playing hours: none, nothing to do)

    def timings(self) -> Timings:
        """The round timings the "Like a person" page shows: typical ones."""
        if self._timings is None:
            self._timings = Timings()
        return self._timings

    def _show_human(self, form: dict[str, Any]) -> None:
        """The "Like a person" tabs: the round's times with the habits that
        are on, and what each habit costs."""
        if not hasattr(self, "habit_cards"):
            return
        on = bool(form.get("human.enabled"))
        habits = {h.key for h in HABITS if on and form.get(f"human.{h.key}")}
        timings = self.timings()
        for village, rows in getattr(self, "human_tables", {}).items():
            table = timings.summary(village, habits)
            for (name, plain, added, total), key in zip(table, [*timings_phases(village), "total"]):
                cells = rows[key]
                cells[0].setText(name)
                cells[1].setText(duration(plain))
                cells[2].setText(cost(added) if added >= 0.005 else "–")
                cells[3].setText(duration(total))
            self.human_notes[village].setText(
                "Typical times (from test runs). Upgrades and village care vary a lot with what there is to do.")
        for key, card in self.habit_cards.items():
            habit = next(h for h in HABITS if h.key == key)
            home, builder = timings.habit_cost("home", key), timings.habit_cost("builder", key)
            if key == "odd_hours":
                price = "Adds no time to a round: it plays a little less of the first and last hour each day."
            elif key in ("tap_spread", "chore_order") or max(home, builder) < 0.005:
                price = "Adds no time."
            else:
                price = f"Adds about {cost(home).lstrip('+')} per home round, {cost(builder).lstrip('+')} per " \
                        "builder base round."
            card.help_text = f"{habit.text} {price}"
            if not card.contentLabel.text().startswith("⚠"):
                card.setContent(card.help_text)

    def _when_to_play(self, page: Page) -> None:
        hours_group = page.add(SettingCardGroup("Playing hours"))
        self.switch(hours_group, "schedule.enabled", FIF.CALENDAR, "Only play at certain hours",
                    "Off: plays whenever it's running. On: only in the hours lit up below (your PC's time).")
        grid_card = SimpleCardWidget()
        grid_card.setFixedHeight(150)
        grid = QGridLayout(grid_card)
        grid.setContentsMargins(16, 14, 16, 14)
        grid.setSpacing(6)
        hour_buttons = {}
        for h in range(24):
            b = toggle_button(f"{h:02d}")
            b.setMinimumWidth(36)  # twelve share the card's width: fixed widths overlapped at the window's smallest
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            b.setToolTip(f"{h:02d}:00 to {h:02d}:59")
            grid.addWidget(b, h // 12, h % 12)
            hour_buttons[h] = b
        binding = self._bind("schedule.active_hours", bind_toggles(hour_buttons))
        presets = QHBoxLayout()
        preset_buttons = []
        for label, chosen in (("All day", range(24)), ("Nights off (00–07)", range(8, 24)),
                              ("Evenings (17–23)", range(17, 24)), ("None", ())):
            b = PushButton(label)
            b.clicked.connect(lambda _=False, c=chosen: binding.set(list(c)))
            presets.addWidget(b)
            preset_buttons.append(b)
        presets.addStretch(1)
        grid.addLayout(presets, 2, 0, 1, 12)
        binding.widgets.extend(preset_buttons)
        self.hours_error = CaptionLabel("")
        tint(self.hours_error, BAD)
        grid.addWidget(self.hours_error, 3, 0, 1, 12)
        hours_group.addSettingCard(grid_card)
        self.depends("schedule.enabled", "schedule.active_hours")

        breaks = page.add(SettingCardGroup("Breaks"))
        self.switch(breaks, "schedule.breaks", FIF.CAFE, "Take breaks",
                    "Rests now and then, at random, to play more like a person.")
        self.segments(breaks, "schedule.break_by", FIF.SYNC, "Break after",
                      "Attacks: a break after a number of attacks. Minutes of play: after a time, attacks or "
                      "not (the one to use with attacking off).", {"attacks": "Attacks", "minutes": "Minutes of play"},
                      width=130)
        self.number_range(breaks, "schedule.break_every_min", "schedule.break_every_max", FIF.DATE_TIME,
                          "Every", "A new random number of attacks after each break.", "attacks")
        self.number_range(breaks, "schedule.break_play_min", "schedule.break_play_max", FIF.DATE_TIME,
                          "Every", "Minutes of play, a new random number after each break.", "min of play")
        self.number_range(breaks, "schedule.break_minutes_min", "schedule.break_minutes_max", FIF.STOP_WATCH,
                          "For", "Minutes, picked at random.", "min")
        self.depends("schedule.breaks", "schedule.break_by", "schedule.break_every_min", "schedule.break_every_max",
                     "schedule.break_play_min", "schedule.break_play_max", "schedule.break_minutes_min",
                     "schedule.break_minutes_max")
        self.shown_when("schedule.break_by", "schedule.break_every_min", "schedule.break_every_max", when="attacks")
        self.shown_when("schedule.break_by", "schedule.break_play_min", "schedule.break_play_max", when="minutes")
        self.number(breaks, "schedule.day_off_every", FIF.CALENDAR, "A day off about every",
                    "About one day in this many, it doesn't play at all. 0 = never.", "days")

        stop = page.add(SettingCardGroup("When to stop"))
        storages = QWidget()
        row = QHBoxLayout(storages)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(8)
        buttons = {}
        for key, name in (("gold", "Gold"), ("elixir", "Elixir"), ("dark", "Dark")):
            b = toggle_button(icons.icon(key, 28), f"  {name}")
            b.setMinimumWidth(104)
            b.setIconSize(QSize(28, 28))
            b.setMinimumHeight(44)
            b.setToolTip(f"Stop once your {name.lower()} storage is full")
            row.addWidget(b)
            buttons[key] = b
        self._bind("bot.stop_when_full", bind_toggles(buttons))
        self.stop_full_buttons = buttons
        card = self._card(stop, "bot.stop_when_full", FIF.POWER_BUTTON, "When these storages are full",
                          "Stops once every resource picked is full. With Auto switch, moves to the "
                          "other village first; to another account, if the Farms page says so.",
                          storages)
        card.setFixedHeight(96)
        self.switch(stop, "bot.keep_on_when_full", FIF.SYNC, "Keep donating and collecting when full",
                    "Stops attacking only: donating, collecting and upgrades go on, and attacks start again "
                    "once there's room.")
        self._stop_amounts(stop)
        self.number_range(stop, "schedule.daily_attacks_min", "schedule.daily_attacks_max", FIF.FLAG,
                          "Attacks per day", "Randomly picks a number in this range each day, then waits for the "
                          "next day. 0 to 0 = no limit.", "attacks")
        self.switch(stop, "builder.return_home_after", FIF.AIRPLANE, "Sail home when the bot stops",
                    "Ends in the home village rather than the builder base.")

    PREVIEW_WIDTH = 360  # px: the Pictures tab's preview of the picture in use

    def _vision_group(self, tab: Page) -> None:
        """Advanced → Help: what the bot finds on the screen, without attacking."""
        check = tab.add(SettingCardGroup("Check the bot's vision"))
        see = PushButton(FIF.VIEW, "What the bot sees")
        see.clicked.connect(self._inspect_screen)
        self.see_button = see
        self._card(check, None, FIF.SEARCH, "Look at a base",
                   "Show a base being scouted in the game, then press: shows the loot, troop cards and deploy "
                   "points it finds, without attacking.", see)
        self.seen_text = BodyLabel("")
        self.seen_text.setWordWrap(True)
        self.seen_view = QLabel()
        self.seen_view.setAlignment(Qt.AlignCenter)
        self.seen_full = None
        self.seen_zoom = PushButton(FIF.SEARCH, "Open full-size inspection")
        self.seen_zoom.clicked.connect(self._zoom_seen)
        for w in (self.seen_text, self.seen_view, self.seen_zoom):
            w.hide()
            tab.add(w)

    def _bug_report(self, page: Page) -> None:
        """Advanced → Help: the vision check, the log to copy, and the error screenshots
        with names blocked out."""
        from farmbot import redact

        self._vision_group(page)
        group = page.add(SettingCardGroup("Log"))
        self.report_errors = QLabel()
        self.report_errors.setToolTip("Errors in the step-by-step log since COCFARM was opened")
        copy_logs = PrimaryPushButton(FIF.COPY, "Copy for a bug report")
        copy_logs.clicked.connect(self._copy_logs)
        self.copy_logs_button = copy_logs
        self._card(group, None, FIF.DOCUMENT, "Copy the log",
                   "Your emulator, settings and log, personal details taken out. Paste it into the bug report.",
                   self.report_errors, copy_logs)
        self._show_error_count()
        self._ai_group(page)

        page.add(SubtitleLabel("Error screenshots"))
        page.add(_muted(BodyLabel(
            f"What the game showed when a round failed, from the last {redact.KEEP_DAYS} days. COCFARM blocks out "
            "by itself the name and clan at the top left (yours, or the defender's in an attack), clan chat, the "
            "names on a war map, and the Clan Castle when it has a picture of it (Pictures → Clan Castle). Drag "
            "on the picture to block more; drag a box to move it, or its edges and corners to resize it; "
            "right-click one to take it off. The saved files aren't changed."))).setWordWrap(True)
        body = QHBoxLayout()
        body.setSpacing(12)
        self.error_screen_list = ListWidget()
        self.error_screen_list.setFixedWidth(170)
        self.error_screen_list.setMinimumHeight(300)
        self.error_screen_list.currentRowChanged.connect(self._error_screen_selected)
        body.addWidget(self.error_screen_list)
        right = QVBoxLayout()
        right.setSpacing(8)
        self.error_screen_status = CaptionLabel("")
        self.error_screen_status.setWordWrap(True)
        right.addWidget(self.error_screen_status)
        buttons = QHBoxLayout()
        buttons.setSpacing(6)
        self.copy_screen_button = PrimaryPushButton(FIF.COPY, "Copy picture")
        self.copy_screen_button.setToolTip("Shows the picture just as it will go, to check, then copies it: paste it "
                                           "into the bug report's Screenshots box with Ctrl+V")
        self.copy_screen_button.clicked.connect(self._copy_error_screen)
        self.remove_box_button = PushButton(FIF.DELETE, "Remove")
        self.remove_box_button.setToolTip("Takes the picked box off (or right-click a box, or press Delete)")
        self.remove_box_button.clicked.connect(lambda: self.error_canvas.remove_selected())
        self.undo_block_button = PushButton(FIF.RETURN, "Undo")
        self.undo_block_button.setToolTip("Takes back the last change to the boxes (Ctrl+Z)")
        self.undo_block_button.clicked.connect(lambda: self.error_canvas.undo())
        self.reset_boxes_button = PushButton(FIF.CANCEL, "Start over")
        self.reset_boxes_button.setToolTip("Back to the boxes COCFARM put there by itself")
        self.reset_boxes_button.clicked.connect(self._reset_boxes)
        buttons.addWidget(self.copy_screen_button)
        buttons.addStretch(1)
        for w in (self.remove_box_button, self.undo_block_button, self.reset_boxes_button):
            buttons.addWidget(w)
        right.addLayout(buttons)
        self.error_canvas = RedactEditor()
        self.error_canvas.on_change = self._error_changed
        right.addWidget(self.error_canvas, 1)
        body.addLayout(right, 1)
        page.layout_.addLayout(body)
        self.error_screens: list[Path] = []
        self._error_shot = None  # (file, the screenshot as saved, the boxes COCFARM put there by itself)
        self._refresh_error_screens()

    @property
    def _error_view(self) -> np.ndarray | None:
        """The picked error screenshot, blocked out as shown."""
        return self.error_canvas.view() if self._error_shot else None

    def _refresh_error_screens(self) -> None:
        """The error screenshots of the last week, newest first (the one
        showing stays picked)."""
        from farmbot import redact

        if not hasattr(self, "error_screen_list"):
            return
        showing = self._error_shot[0] if self._error_shot else None
        self.error_screens = redact.recent(instances.resolve(self.config, self.config.bot.error_screens
                                                             or "screens/errors"))
        lst = self.error_screen_list
        lst.blockSignals(True)
        lst.clear()
        for path in self.error_screens:
            lst.addItem(f"{redact.taken_at(path):%a %d %b, %H:%M:%S}")
        lst.blockSignals(False)
        if not self.error_screens:
            self._error_shot = None
            self.error_canvas.clear()
            self.error_screen_status.setText(f"No error screenshots from the last {redact.KEEP_DAYS} days.")
            tint(self.error_screen_status, MUTED)
            self._error_buttons()
            return
        row = self.error_screens.index(showing) if showing in self.error_screens else 0
        lst.blockSignals(True)
        lst.setCurrentRow(row)
        lst.blockSignals(False)
        if self.error_screens[row] != showing:
            self._error_screen_selected(row)

    def _error_screen_selected(self, row: int) -> None:
        from farmbot import redact

        if not 0 <= row < len(self.error_screens):
            return
        path = self.error_screens[row]
        screen = redact.load(path)
        if screen is None:
            self._error_shot = None
            self.error_canvas.clear()
            self.error_screen_status.setText(f"Couldn't open {path.name}.")
            tint(self.error_screen_status, BAD)
            self._error_buttons()
            return
        found = redact.block(screen, self.library()).areas
        self._error_shot = (path, screen, found)
        self.error_canvas.set_image(screen, found)
        self._error_changed()

    def _error_changed(self) -> None:
        from farmbot import redact

        if not self._error_shot:
            return
        text, warn = redact.describe(self.error_canvas.areas, self._error_shot[2])
        self.error_screen_status.setText(text)
        tint(self.error_screen_status, WARN if warn else MUTED)
        self._error_buttons()

    def _error_buttons(self) -> None:
        editor = self.error_canvas
        have = self._error_shot is not None
        picked = editor.areas[editor.selected][0] if have and editor.selected is not None else None
        self.copy_screen_button.setEnabled(have)
        self.reset_boxes_button.setEnabled(have)
        self.remove_box_button.setEnabled(picked is not None)
        self.undo_block_button.setEnabled(have and editor.can_undo())

    def _block_by_hand(self, rect: Rect) -> None:
        """A box of the user's own over ``rect`` (as if dragged)."""
        if self._error_shot:
            self.error_canvas.add("by hand", rect)

    def _reset_boxes(self) -> None:
        if self._error_shot:
            self.error_canvas.reset(self._error_shot[2])

    def _review(self, action: str) -> np.ndarray | None:
        """The picture, shown just as it will go to be looked over (and more
        blocked on it): what to share, or None if the user went back. What
        was changed there stays, either way."""
        if not self._error_shot:
            return None
        _path, screen, found = self._error_shot
        box = ShareDialog(screen, self.error_canvas.areas, found, action, self)
        shared = box.exec()
        if box.editor.areas != self.error_canvas.areas:
            self.error_canvas.reset(box.editor.areas)
        return box.editor.view() if shared else None

    def _copy_error_screen(self) -> None:
        image = self._review("Copy")
        if image is None:
            return
        QApplication.clipboard().setPixmap(to_pixmap(image))
        notice(InfoBarIcon.SUCCESS, "Copied the picture",
               "Just as you checked it. Paste it into the bug report's Screenshots box (Ctrl+V).",
               duration=5000, parent=self)

    def _pictures(self, page: Page) -> None:
        body = QHBoxLayout()
        body.setSpacing(16)
        self.picture_list = ListWidget()
        self.picture_list.setFixedWidth(240)
        self.picture_list.setMinimumHeight(480)
        self.picture_list.currentRowChanged.connect(lambda _: self._picture_selected())
        body.addWidget(self.picture_list)

        right = QVBoxLayout()
        right.setSpacing(10)
        self.picture_title = SubtitleLabel("")
        self.picture_title.setWordWrap(True)
        self.picture_where = BodyLabel("")
        self.picture_where.setWordWrap(True)
        self.picture_status = CaptionLabel("")
        self.picture_status.setWordWrap(True)
        # The picture, and what's known of it under it: a wide one (a window's
        # title) beside the words would squeeze them into a column.
        current = QVBoxLayout()
        current.setSpacing(4)
        self.picture_preview = QLabel()
        self.picture_preview.setFixedHeight(56)
        self.picture_preview.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        current.addWidget(self.picture_preview)
        current.addWidget(self.picture_status)
        for w in (self.picture_title, self.picture_where):
            right.addWidget(w)
        right.addLayout(current)

        buttons = QHBoxLayout()
        self.capture_button = PrimaryPushButton(FIF.CAMERA, "Take screenshot")
        self.capture_button.setToolTip("Grab the game screen from the device")
        self.capture_button.clicked.connect(self._capture_screen)
        open_button = PushButton(FIF.FOLDER, "Open image…")
        open_button.clicked.connect(self._open_screen)
        self.variant_name = LineEdit()
        self.variant_name.setPlaceholderText("name, e.g. gold")
        self.variant_name.setFixedWidth(160)
        self.variant_name.textChanged.connect(lambda _: self._crop_changed())
        self.save_picture_button = PrimaryPushButton(FIF.SAVE, "Save picture")
        self.save_picture_button.clicked.connect(self._save_picture)
        # Two rows, so the panel fits beside the list at the window's smallest.
        for w in (self.capture_button, open_button):
            buttons.addWidget(w)
        buttons.addStretch(1)
        right.addLayout(buttons)
        save_row = QHBoxLayout()
        save_row.addWidget(self.variant_name)
        save_row.addWidget(self.save_picture_button)
        save_row.addStretch(1)
        right.addLayout(save_row)

        self.canvas = CropCanvas()
        self.canvas.on_change = self._crop_changed
        right.addWidget(self.canvas, 1)
        self.crop_info = CaptionLabel("")
        right.addWidget(self.crop_info)
        body.addLayout(right, 1)
        page.layout_.addLayout(body)
        self._refresh_pictures()

    def _refresh_pictures(self, keep: str | None = None) -> None:
        library = self.library()
        row = self.picture_list.currentRow()
        self.picture_list.blockSignals(True)
        self.picture_list.clear()
        for picture in catalog.PICTURES:
            have = catalog.present(library, picture)
            recommended = picture.feature == catalog.QUICK_EXIT
            mark = "✓" if have else "✗" if picture.required else "!" if recommended else "○"
            item = QListWidgetItem(f"{mark}  {picture.title}")
            item.setData(Qt.UserRole, picture.name)
            item.setToolTip(f"{picture.feature}{' (required)' if picture.required else ''}: "
                            f"{'in place' if have else 'missing'}")
            item.setForeground(QColor(str(GOOD if have else BAD if picture.required else WARN if recommended else MUTED)))
            self.picture_list.addItem(item)
        if keep:
            row = next(i for i, p in enumerate(catalog.PICTURES) if p.name == keep)
        elif row < 0:  # the first picture worth adding
            row = next((i for i, p in enumerate(catalog.PICTURES)
                        if (p.required or p.feature == catalog.QUICK_EXIT) and not catalog.present(library, p)), 0)
        self.picture_list.blockSignals(False)
        self.picture_list.setCurrentRow(row)
        self._picture_selected()

    def selected_picture(self) -> catalog.Picture:
        item = self.picture_list.currentItem()
        return catalog.BY_NAME[item.data(Qt.UserRole)] if item else catalog.PICTURES[0]

    def _picture_selected(self) -> None:
        picture = self.selected_picture()
        library = self.library()
        self.picture_title.setText(picture.title + ("  · required" if picture.required else ""))
        self.picture_where.setText(f"{picture.where}\nNeeded for: {picture.feature}.")
        self.variant_name.setVisible(picture.folder)
        paths = library.paths(picture.name)
        if paths:
            pixmap = QPixmap(str(paths[0]))
            # At most 56 tall and PREVIEW_WIDTH wide, never stretched: a wide one never widens the page.
            scale = min(56 / max(pixmap.height(), 1), self.PREVIEW_WIDTH / max(pixmap.width(), 1), 1.0)
            self.picture_preview.setPixmap(pixmap.scaled(round(pixmap.width() * scale), round(pixmap.height() * scale),
                                                         Qt.KeepAspectRatio, Qt.SmoothTransformation))
            extra = f" (+{len(paths) - 1} more)" if len(paths) > 1 else ""
            self.picture_status.setText(f"✓ Added{extra}. Saving a new one replaces it." if not picture.folder else
                                        f"✓ {len(paths)} picture(s) added. Saving adds another.")
            tint(self.picture_status, GOOD)
        else:
            self.picture_preview.clear()
            if picture.required:
                text, colour = "✗ Not added yet.", BAD
            elif picture.feature == catalog.QUICK_EXIT:
                text, colour = "! Recommended: until it's added, the bot closes the game to leave each battle.", WARN
            else:
                text, colour = "○ Not added (optional).", MUTED
            self.picture_status.setText(text)
            tint(self.picture_status, colour)
        self._crop_changed()

    def _crop_changed(self) -> None:
        crop = self.canvas.crop()
        picture = self.selected_picture()
        needs_name = picture.folder and not self.variant_name.text().strip()
        self.save_picture_button.setEnabled(crop is not None and not needs_name)
        if self.canvas.image is None:
            self.crop_info.setText("")
            return
        if crop is None:
            self.crop_info.setText("Drag a box around the button's text. Leave out timers, numbers and anything that moves.")
            tint(self.crop_info, MUTED)
            return
        r = self.canvas.selection()
        lookalike = catalog.lookalike_score(self.canvas.image, crop)
        risky = lookalike >= self.config.bot.threshold - 0.05
        self.crop_info.setText(f"Box {r.w}×{r.h} at ({r.x}, {r.y}). "
                               + (f"⚠ Something else on screen looks {lookalike:.0%} similar: crop tighter."
                                  if risky else f"✓ Unique on this screen (next best {max(lookalike, 0):.0%}).")
                               + ("  Enter a name first." if needs_name else ""))
        tint(self.crop_info, WARN if risky or needs_name else GOOD)

    def _capture_screen(self) -> None:
        if not self._autosave():
            return
        self.capture_button.setEnabled(False)
        self.crop_info.setText("Taking a screenshot…")
        tint(self.crop_info, MUTED)

        def work() -> None:
            from farmbot.platform import open_device
            from farmbot.game import normalize_screen
            from farmbot.vision import Vision

            try:
                raw = open_device(self.config.device).screenshot()
                vision = Vision(self.library(), self.config.bot.threshold)
                self.events.put(("screen", normalize_screen(raw, vision, self.config.device.ui_scale)))
            except Exception as exc:
                log.warning("Couldn't take the screen: %s", diag.failure(exc))
                self.events.put(("screen", str(exc)))

        self._spawn(work)

    def _open_screen(self) -> None:
        import cv2

        from farmbot.game import normalize_screen
        from farmbot.vision import Vision

        path, _ = QFileDialog.getOpenFileName(self, "Open screenshot", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if not path:
            return
        image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            notice(InfoBarIcon.ERROR, "Can't open that file", path, duration=4000, parent=self)
            return
        vision = Vision(self.library(), self.config.bot.threshold)
        self.canvas.set_image(normalize_screen(image, vision, self.config.device.ui_scale))

    def _show_screen(self, result) -> None:
        self.capture_button.setEnabled(True)
        if isinstance(result, str):
            self.crop_info.setText(f"✗ {result}")
            tint(self.crop_info, BAD)
        else:
            self.canvas.set_image(result)

    def _save_picture(self) -> None:
        crop = self.canvas.crop()
        if crop is None:
            return
        picture = self.selected_picture()
        try:
            catalog.save_crop(Path(self.config.bot.templates), picture, crop, self.variant_name.text().strip())
        except OSError as exc:
            notice(InfoBarIcon.ERROR, "Couldn't save", str(exc), duration=4000, parent=self)
            return
        notice(InfoBarIcon.SUCCESS, "Picture saved", f"{picture.title}: COCFARM uses it from now on.", duration=2500,
               parent=self)
        self.canvas.select(None)
        self._refresh_pictures(keep=picture.name)

    # ------------------------------------------------------------ emulator
    def _emulator_cards(self, group: SettingCardGroup) -> None:
        """Advanced → Emulator's first cards: the emulator, its instance, and
        the connection and game check (the onboarding walks through these too)."""
        self.segments(group, "device.mode", FIF.PHONE, "Emulator",
                      "The Android emulator Clash of Clans runs in on this PC. Other: any device by its address "
                      "(below).", {"bluestacks": "BlueStacks", "ldplayer": "LDPlayer", "mumu": "MuMu",
                                   "manual": "Other"}, width=90)
        self.bluestacks_info = BodyLabel("")
        self.bluestacks_info.setWordWrap(True)
        self.bluestacks_info.setMinimumWidth(240)
        self.bluestacks_info.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        refresh = PushButton(FIF.SYNC, "Look again")
        refresh.setToolTip("Look for BlueStacks, LDPlayer and MuMu again, e.g. after installing one")
        refresh.clicked.connect(self._find_bluestacks)
        self.found_card = self._card(group, None, FIF.VIEW, "On this PC", "", self.bluestacks_info, refresh)
        self.instance_box = EditableComboBox()
        self.instance_box.setFixedWidth(240)
        self.instance_box.setPlaceholderText("Main instance")
        self._bind("device.bluestacks_instance", bind_combo(self.instance_box))
        self.instance_card = self._card(group, "device.bluestacks_instance", FIF.APPLICATION, "BlueStacks window",
                                        "Which BlueStacks instance plays the game. Empty uses the main one.",
                                        self.instance_box)
        self.depends("device.mode", "device.bluestacks_instance", when="bluestacks")
        self.switch(group, "device.launch_emulator", FIF.ROBOT, "Open the emulator automatically",
                    "When you press Start and it isn't open yet.")

        test = PushButton(FIF.SYNC, "Check now")
        test.clicked.connect(self._test_connection)
        self.test_button = test
        self.device_result = CaptionLabel("Not checked yet")
        self.device_result.setWordWrap(True)
        tint(self.device_result, MUTED)
        self._card(group, None, FIF.CONNECT, "Check the connection",
                   "Opens the emulator if needed and sets it up for COCFARM (it may restart once).",
                   self.device_result, test)
        self.game_installed = CaptionLabel("Not checked yet")
        self.game_logged_in = CaptionLabel("Not checked yet")
        for label in (self.game_installed, self.game_logged_in):
            label.setWordWrap(True)
            tint(label, MUTED)
        self._card(group, None, FIF.GAME, "Clash of Clans installed",
                   "Install it from the Play Store inside the emulator.", self.game_installed)
        self._card(group, None, FIF.VPN, "Signed in to your account",
                   "Open the game once in the emulator and sign in; COCFARM can't do this part.", self.game_logged_in)
        self.fix_button = PrimaryPushButton("")
        self.fix_button.clicked.connect(lambda: self._do_fix(self.fix_action, retry=self._test_connection))
        self.fix_action = ""
        self.fix_card = self._card(group, None, FIF.INFO, "What to do", " ", self.fix_button)
        self.fix_card.hide()

    def show_onboarding(self) -> None:
        """A new install's guided tour (farmbot/tour.py), until it's finished or skipped."""
        if self.onboarding_dialog is not None or not onboarding.due(self.config_path):
            return
        from farmbot import tour

        tour.show(self, self.tour_step)

    def reopen(self) -> FarmbotWindow:
        """This (main) window made again, e.g. in another language: the new
        one opens where this one was, this one closes. Its tour, if it's not
        done, shows again in the new one past its language step."""
        for attr in ("_wake_server", "_show_server"):
            server = getattr(self, attr, None)
            if server is not None:  # (the new window listens for a second COCFARM instead)
                server.close()
                setattr(self, attr, None)
        before = getattr(self, "_before_tour", None)  # (the size it goes back to after the tour)
        new = FarmbotWindow(str(self.config_path))
        new.tour_step = 1  # (tour.WELCOME: the step after the language)
        new.listen_for_wake()
        new.setGeometry(self.geometry())
        if self.onboarding_dialog is not None:
            # The tour opens in the new window before it shows: no glimpse of the Dashboard behind it.
            new.show_onboarding()
            new.setGeometry(self.geometry())
            if before is not None:
                new._before_tour = before
            self.onboarding_dialog.done_ = True
        new.setWindowOpacity(0.0)
        new.show()  # (shown before this one closes: COCFARM stays open)
        fade = QPropertyAnimation(new, b"windowOpacity", new)
        fade.setDuration(220)
        fade.setStartValue(0.0)
        fade.setEndValue(1.0)
        fade.setEasingCurve(QEasingCurve.OutCubic)

        def swapped() -> None:
            if self.onboarding_dialog is not None:
                self.onboarding_dialog.close()
                self.onboarding_dialog = None
            self.close()
            self.deleteLater()

        fade.finished.connect(swapped)
        fade.start()
        return new

    def _mirror(self, path: str, binding: Binding, card: Card) -> None:
        """Show the setting ``path`` (bound elsewhere) on a second card too."""
        self.mirrors.setdefault(path, []).append(binding)
        self.mirror_cards.setdefault(path, []).append(card)

        def changed(*_):
            if not self._syncing and self._value(path) != binding.get():
                self._set_value(path, binding.get())

        binding.connect(changed)

    def _sync_mirrors(self) -> None:
        self._syncing = True
        try:
            for path, bindings in self.mirrors.items():
                value = self._value(path)
                for b in bindings:
                    if b.get() != value:
                        b.set(value)
        finally:
            self._syncing = False

    def show_village(self) -> None:
        """The village data kept for this account, in a window."""
        self._dialog = VillageDialog(self.village_file(self.config.profiles.active or None), self)
        self._dialog.show()

    def _minimums_typed(self, *_) -> None:
        self.config.search.minimums_by_hand = True
        self._show_suggested()

    def _suggested_switched(self, on: bool) -> None:
        if on == (not self.config.search.minimums_by_hand):
            return  # (shown again, not switched)
        if on:
            self._suggested_minimums()
        else:  # the amounts stay as they are, now yours
            self.config.search.minimums_by_hand = True
            self._show_suggested()
            self._changed()

    def show_suggested_table(self) -> None:
        village = self.current_village()
        self._dialog = SuggestedDialog(village.town_hall if village else None, self)
        self._dialog.show()

    def _suggested_minimums(self) -> None:
        """Back to the Town Hall's amounts (or the starting ones), which then
        follow the Town Hall again."""
        from farmbot.config import SEARCH_DEFAULTS, town_hall_minimums

        self.config.search.minimums_by_hand = False
        village = self.current_village()
        amounts = town_hall_minimums(village.town_hall) if village else SEARCH_DEFAULTS
        for kind, amount in amounts.items():
            self.bindings[f"search.min_{kind}"].set(f"{amount:,}")
        self._show_suggested()
        self._changed()

    def _show_suggested(self) -> None:
        from farmbot.config import town_hall_minimums

        card = getattr(self, "suggested_card", None)
        if card is None:
            return
        by_hand = self.config.search.minimums_by_hand
        switch = self.suggested_switch
        if switch.isChecked() == by_hand:
            switch.blockSignals(True)
            switch.setChecked(not by_hand)
            switch.blockSignals(False)
        village = self.current_village()
        if village is None:
            amounts = "Your Town Hall isn't known yet (the bot reads it from the game): 300,000 gold and elixir. "
        else:
            amount = town_hall_minimums(village.town_hall)["gold"]
            amounts = f"Town Hall {village.town_hall}: {amount:,} gold and {amount:,} elixir. "
        # Each part in the window's language: the joined text is none the catalog has.
        card.help_text = tr(amounts) + tr("Off: the amounts above are yours and stay as you set them." if by_hand else
                                          "They follow your Town Hall as it goes up. Typing your own turns this off.")
        card.show_error(None)

    def _fit_search_minimums(self, storage: dict[str, int] | None = None) -> None:
        """Search minimums never set by hand: from the Town Hall if it's
        known, else the storages (``storage``: just read; None: as shown),
        as the bot does (see ``config.search_minimums_for``)."""
        from farmbot.config import search_minimums_for

        paths = {k: f"search.min_{k}" for k in ("gold", "elixir", "dark")}
        if any(self._value(p) is None for p in paths.values()):
            return
        try:
            current = {k: parse_amount(self._value(p) or "0") for k, p in paths.items()}
            if storage is None:
                storage = {k: parse_amount(self._value(f"storage.{k}")) for k in paths
                           if str(self._value(f"storage.{k}") or "").strip()}
        except ValueError:
            return
        village = self.current_village()
        for kind, least in search_minimums_for(storage, current, village and village.town_hall,
                                               self.config.search.minimums_by_hand).items():
            if self._value(paths[kind]) != f"{least:,}":
                self._set_value(paths[kind], f"{least:,}")

    def _emulator_defaults(self) -> ListCard:
        """What COCFARM sets each emulator to (``farmbot/standard.py``): shown,
        not settings."""
        card = ListCard("Emulator set-up (fixed)",
                        "What COCFARM sets each emulator to. Changes in the emulator are put back when it connects.")
        grid = QGridLayout()
        grid.setHorizontalSpacing(24)
        grid.setVerticalSpacing(4)
        rows = emulator_defaults()
        names = list(rows)
        for col, name in enumerate(names, start=1):
            grid.addWidget(StrongBodyLabel(name), 0, col)
        for row, setting in enumerate(rows[names[0]], start=1):
            grid.addWidget(_muted(BodyLabel(setting)), row, 0)
            for col, name in enumerate(names, start=1):
                grid.addWidget(BodyLabel(rows[name][setting]), row, col)
        grid.setColumnStretch(len(names) + 1, 1)
        card.column.addLayout(grid)
        self.emulator_defaults_card = card
        return card

    def _do_fix(self, action: str, retry: Callable[[], None]) -> None:
        """The button under a problem: do the next step it names."""
        if action == "setup":  # the emulator or its instance
            self.show_page("Advanced", "settings")
        elif action == "autostart":
            self.bindings["device.launch_emulator"].set(True)
            self._autosave()
            retry()
        elif action == "pictures":
            self.show_page("Advanced", "pictures")
        elif action == "logs":
            import os

            folder = Path("logs").resolve()
            folder.mkdir(exist_ok=True)
            os.startfile(str(folder))  # Windows: opens it in Explorer
        else:
            retry()

    # ------------------------------------------------------------ advanced
    def _advanced(self) -> TabbedPage:
        page = TabbedPage("advanced", "Advanced", "Technical settings most players never need, alerts on your "
                          "phone, and the tools for teaching COCFARM new buttons.")
        tab = page.tab("settings", "Emulator", "How COCFARM finds and controls the emulator: set once.")
        emulator = tab.add(SettingCardGroup("Emulator"))
        self._emulator_cards(emulator)
        # Set once and rarely looked at again: folded.
        link = MoreCard("ADB and sound", "Turning on ADB, which ADB program, and keeping the emulator muted")
        self.switch(link, "device.enable_adb", ICON_TOOLS, "Turn on ADB",
                    "ADB is how COCFARM controls the emulator in the background. If it's off, COCFARM turns it on "
                    "(the emulator restarts once).")
        self.depends("device.mode", "device.enable_adb", when=("bluestacks", "ldplayer"))  # always on in MuMu
        self.switch(link, "device.mute", FIF.MUTE, "Keep the emulator muted",
                    "Turns the emulator's sound down to nothing each time COCFARM connects to it. On by default. "
                    "Off: the volume is left as you set it.")
        # Only shown, never changed, and rarely looked at: folded too.
        fixed = MoreCard("Emulator set-up", "The screen, frame rate and memory COCFARM sets each emulator to")
        fixed.addSettingCard(self._emulator_defaults())
        self.ldplayer_box = EditableComboBox()
        self.ldplayer_box.setFixedWidth(240)
        self.ldplayer_box.setPlaceholderText("Newest installed")
        self._bind("device.ldplayer", bind_combo(self.ldplayer_box))
        self._card(emulator, "device.ldplayer", FIF.APPLICATION, "LDPlayer version",
                   "Which LDPlayer to use (9 or newer). Empty uses the newest one installed.", self.ldplayer_box)
        self.number(emulator, "device.ldplayer_index", FIF.COPY, "LDPlayer instance number",
                    "1 is the first instance in LDMultiPlayer.")
        self.depends("device.mode", "device.ldplayer", "device.ldplayer_index", when="ldplayer")
        self.number(emulator, "device.mumu_index", FIF.COPY, "MuMu instance number",
                    "1 is the first instance in MuMu Multi-instance.")
        self.depends("device.mode", "device.mumu_index", when="mumu")
        self.text(emulator, "device.serial", FIF.CONNECT, "Device address",
                  "For Emulator = Other: the ADB address of any emulator or phone, e.g. 127.0.0.1:5555.", width=200)
        self.depends("device.mode", "device.serial", when="manual")
        self.text(link, "device.adb_path", ICON_TOOLS, "ADB program",
                  "\"adb\" uses the one that comes with the emulator; or the full path to adb.exe.", width=200)
        _add_expanding(emulator, fixed)
        _add_expanding(emulator, link)

        tab = page.tab("app", "App", "COCFARM itself: how it looks, and its updates.")
        look = tab.add(SettingCardGroup("Appearance"))
        self.segments(look, "bot.theme", FIF.PALETTE, "Theme", "Light or dark window. Follow Windows uses your "
                      "Windows setting.", THEMES, width=120)
        from farmbot import gui_lang

        languages = ComboBox()
        self._bind("bot.language", bind_choice(languages, {
            code: own if own == name else f"{own} · {name}"  # the language Windows is in first
            for code, name, own in i18n.available(first=gui_lang.system_language())}))
        languages.setMinimumWidth(220)
        languages.setMaxVisibleItems(10)  # (30 languages: the list scrolls rather than fill the screen)
        self._card(look, "bot.language", FIF.LANGUAGE, "Language", "The window's language. It changes when "
                   "COCFARM opens again.", languages)

        updates = tab.add(SettingCardGroup("Updates"))
        self.update_button = PushButton(FIF.SYNC, "Check now")
        self.update_button.clicked.connect(self._update_clicked)
        self.update_progress = ProgressBar()
        self.update_progress.setFixedWidth(160)
        self.update_progress.hide()
        self.update_card = self._card(updates, None, FIF.UPDATE, f"COCFARM {__version__}",
                                      "Updates come from COCFARM's GitHub releases. Your settings and history are kept.",
                                      self.update_progress, self.update_button)
        news = PushButton(FIF.MEGAPHONE, "What's new")
        news.clicked.connect(lambda: self._whats_new(force=True))
        self.update_card.hBoxLayout.insertWidget(self.update_card.hBoxLayout.indexOf(self.update_button), news)
        self.switch(updates, "bot.check_updates", FIF.ROBOT, "Look for updates by itself",
                    "Checks GitHub when the window opens, and every hour while it's open.")
        if self.farm == 1:  # (one page for every farm: the main window's)
            self._web_group(tab)
        tab = page.tab("alerts", "Alerts", "Messages on your phone through Telegram, or on this PC, so "
                       "you know what the bot did while you were away. Optional: set up any of them.")
        where = tab.add(SettingCardGroup("Where they go"))
        self.text(where, "notify.telegram_token", FIF.SEND, "Telegram bot token",
                  "Messages from your own Telegram bot: write /newbot to @BotFather, then paste the token it gives "
                  "you here.", width=300)
        find_chat = PushButton(FIF.SEARCH, "Find my chat")
        find_chat.setToolTip("Send your bot any message in Telegram first, then press this")
        find_chat.clicked.connect(self._find_telegram_chat)
        self.telegram_chat = LineEdit()
        self.telegram_chat.setFixedWidth(150)
        self._bind("notify.telegram_chat_id", bind_line(self.telegram_chat))
        self._card(where, "notify.telegram_chat_id", FIF.CHAT, "Telegram chat",
                   "Where the bot writes. Send your bot a message in Telegram, then press Find my chat.",
                   self.telegram_chat, find_chat)
        self.switch(where, "notify.desktop", FIF.MEGAPHONE, "Windows notifications",
                    "The same messages as notifications on this PC (they show as from Windows PowerShell).")
        notify = tab.add(SettingCardGroup("Progress and news"))
        self.switch(notify, "notify.on_storage_full", FIF.SAVE, "When storage is full",
                    "A message when the storages you picked on When to play are full, or the amounts you set "
                    "there are reached.")
        self.switch(notify, "notify.on_stopped", FIF.POWER_BUTTON, "When the bot stops",
                    "After a run, or when a problem stops it.")
        self.switch(notify, "notify.daily_summary", FIF.MAIL, "Daily summary",
                    "Yesterday's attacks and loot, sent after midnight.")
        self.switch(notify, "notify.on_raids", Glyph.CASTLE, "After Clan Capital raids",
                    "The districts raided, each with its % destroyed before and after.")
        self.number(notify, "notify.progress_every", FIF.SYNC, "Progress update every",
                    "Attacks, loot and the run so far, every so many attacks. 0: none.", suffix="attacks")
        self.switch(notify, "notify.on_upgrade_done", FIF.CONSTRACT, "When an upgrade is done",
                    "A message once a building, hero or research the village data showed under way is finished.")
        self.switch(notify, "notify.on_upgrade_started", FIF.CONSTRACT, "When an upgrade starts",
                    "A message when COCFARM starts an upgrade: what it is, and when it'll be done.")
        problems = tab.add(SettingCardGroup("When something goes wrong"))
        self.switch(problems, "notify.on_critical_error", FIF.INFO, "When a round fails",
                    "An alert when an error makes COCFARM restart the game, or stops the bot.")
        self.switch(problems, "notify.on_deploy_failed", FIF.PEOPLE, "When troops won't deploy",
                    "An alert when no troop or hero would go down in a battle, after every retry.")
        self.switch(problems, "notify.on_emulator_restart", FIF.PHONE, "When the emulator is restarted",
                    "A message when the game kept failing and COCFARM restarted the emulator.")
        self.number(problems, "notify.alert_cooldown_minutes", FIF.HISTORY, "Same alert at most every",
                    "Repeats inside this time aren't sent; the next alert says how many there were.", suffix="min")
        test_notify = PushButton(FIF.SEND, "Send a test")
        test_notify.clicked.connect(self._test_notify)
        self.notify_result = CaptionLabel("")
        self._card(where, None, FIF.SEND, "Test", "Sends a message to each of the above that's set up.",
                   self.notify_result, test_notify)
        page.tab("report", "Help", "Check what the bot sees, or copy what a bug report needs, with "
                 "your player name, your clan and other personal details taken out.", self._bug_report)
        page.on_show["report"] = self._refresh_error_screens
        page.tab("pictures", "Pictures", "COCFARM finds buttons by comparing the screen with small pictures of "
                 "them. Pick one, show the screen it's on, and drag a box tightly around it.", self._pictures)
        return page

    # ------------------------------------------------------------ dashboard in a browser
    def _web_group(self, tab) -> None:
        group = tab.add(SettingCardGroup("Dashboard in a browser"))
        self.switch(group, "web.enabled", FIF.GLOBE, "Dashboard in a browser",
                    "A page with what the farms are doing, the loot and the latest attacks. It only shows: "
                    "nothing on it starts or changes anything.")
        self.switch(group, "web.api_control", FIF.SETTING, "Allow Agent REST API control",
                    "When enabled, authenticated POST/PATCH endpoints can adjust settings, presets, and farm state.")
        self.number(group, "web.port", FIF.CONNECT, "Port", "The number after the address's colon. Change it "
                    "only if another program uses it.")
        self.switch(group, "web.lan", FIF.PHONE, "Open from other devices",
                    "On: other devices on your network can open it. Off: this PC only.")
        self.web_address = CaptionLabel("Off")
        self.web_address.setTextInteractionFlags(Qt.TextSelectableByMouse)
        copy = PushButton(FIF.COPY, "Copy")
        copy.clicked.connect(lambda: self._copy_text(self._web_url(), "Dashboard URL copied"))
        open_page = PushButton(FIF.LINK, "Open")
        open_page.clicked.connect(self._open_web)
        self.web_buttons = (copy, open_page)
        for button in self.web_buttons:
            button.setEnabled(False)
        self._card(group, None, FIF.LINK, "Address", "Open it in a browser.",
                   self.web_address, copy, open_page)
        self.api_address_label = CaptionLabel("Off")
        self.api_address_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        copy_api = PushButton(FIF.COPY, "Copy URL")
        copy_api.clicked.connect(lambda: self._copy_text(self._api_url(), "Agent API URL copied"))
        open_docs = PushButton(FIF.DOCUMENT, "API Docs")
        open_docs.clicked.connect(self._open_api_docs)
        self.api_key_label = CaptionLabel("—")
        self.api_key_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        copy_key = PushButton(FIF.COPY, "Copy Key")
        copy_key.clicked.connect(lambda: self._copy_text(self.config.web.token or "", "API key copied"))
        rotate_key = PushButton(FIF.SYNC, "Rotate Key")
        rotate_key.clicked.connect(self._rotate_api_key)
        self.api_buttons = (copy_api, open_docs, copy_key, rotate_key)
        for button in self.api_buttons:
            button.setEnabled(False)
        self._card(group, None, FIF.COMMAND_PROMPT if hasattr(FIF, "COMMAND_PROMPT") else FIF.CODE,
                   "Agent REST API", "Local base URL and OpenAPI 3.1 docs (/docs, /openapi.json).",
                   self.api_address_label, copy_api, open_docs)
        self._card(group, None, FIF.VPN if hasattr(FIF, "VPN") else FIF.CERTIFICATE,
                   "API Key (X-API-Key / Bearer)", "Required header token for local AI agent calls.",
                   self.api_key_label, copy_key, rotate_key)
        self.depends("web.enabled", "web.api_control", "web.port", "web.lan")

    def _copy_text(self, text: str, label: str) -> None:
        if not text:
            return
        QApplication.clipboard().setText(text)
        notice(InfoBarIcon.SUCCESS, label, text, duration=2500, parent=self)

    def _open_web(self) -> None:
        import webbrowser

        if self._web_url():
            webbrowser.open(self._web_url())

    def _api_url(self) -> str:
        from farmbot import web

        server = self.web_server
        if server is None:
            return ""
        return web.api_address(server.port, server.lan)

    def _open_api_docs(self) -> None:
        from farmbot import web
        import webbrowser

        server = self.web_server
        if server is not None:
            webbrowser.open(web.docs_address(server.port, server.lan, server.token))

    def _rotate_api_key(self) -> None:
        from farmbot import web

        self.config.web.token = web.new_token()
        accounts.save_active(self.config, self.config_path)
        self._apply_web()
        notice(InfoBarIcon.SUCCESS, "API key rotated", "Update any connected agents with the new key.",
               duration=3500, parent=self)

    def _web_url(self) -> str:
        from farmbot import web

        server = self.web_server
        if server is None:
            return ""
        return web.address(server.port, server.lan, server.token)

    def _apply_web(self) -> None:
        """Start, stop or restart the dashboard's server to match the settings (the main window's)."""
        from farmbot import web, web_controller

        cfg = self.config.web
        if cfg.enabled and not cfg.token:  # (needed on this PC too: a web page made to point here can't know it)
            cfg.token = web.new_token()
            accounts.save_active(self.config, self.config_path)
        want = (cfg.port, cfg.lan, cfg.token, cfg.api_control) if cfg.enabled else None
        server = self.web_server
        have = (server.wanted_port, server.lan, server.token, server.api_control) if server is not None else None
        error = ""
        if want != have:
            if server is not None:
                server.close()
                self.web_server = None
            if want is not None:
                try:
                    self._web_controller = getattr(self, "_web_controller", None) or web_controller.WebController(self)
                    self.web_server = web.Dashboard(
                        self._web_snapshot, cfg.port, cfg.lan, cfg.token,
                        controller=self._web_controller, api_control=cfg.api_control,
                    )
                except OSError as exc:
                    log.warning("Dashboard not started on port %d: %s", cfg.port, exc)
                    error = f"Port {cfg.port} is in use by another program: pick another."
        if hasattr(self, "web_address"):
            url = self._web_url()
            self.web_address.setText(error or url or "Off")
            tint(self.web_address, BAD if error else MUTED)
            for button in self.web_buttons:
                button.setEnabled(bool(url))
        if hasattr(self, "api_address_label"):
            api_url = self._api_url()
            self.api_address_label.setText(error or api_url or "Off")
            tint(self.api_address_label, BAD if error else MUTED)
            self.api_key_label.setText(cfg.token if (cfg.enabled and cfg.token and not error) else "—")
            for button in self.api_buttons:
                button.setEnabled(bool(api_url))

    def _web_snapshot(self) -> dict:
        """What the dashboard shows (on its server's thread: no Qt here, only reads)."""
        from datetime import date, datetime, timedelta

        from farmbot import history
        from farmbot.tasks.search import Loot

        farms = []
        for n, window in sorted(self.farm_windows().items()):
            status = getattr(window, "status_now", None)
            farms.append({"farm": n, "account": window.config.profiles.active,
                          "state": getattr(status, "word", ""), "headline": getattr(status, "headline", ""),
                          "detail": getattr(status, "detail", "")})
        rows = sorted((r for _, found in self._histories() for r in found), key=lambda r: r.time)
        today = date.today()
        week = today - timedelta(days=6)

        def gained(rows) -> Loot:
            return history.sum_loot(r.gained for r in rows)

        def loot(amounts) -> str:
            return f"gold {_short(amounts.gold)} · elixir {_short(amounts.elixir)} · dark {_short(amounts.dark)}"

        todays = [r for r in rows if r.time.date() == today]
        recent = [r for r in rows if r.time.date() >= week]
        s, hour = history.summary(recent), history.per_hour(recent)
        tiles = [("Today", f"{len(todays):,} attacks", loot(gained(todays))),
                 ("Last 7 days", f"{len(recent):,} attacks", loot(gained(recent))),
                 ("Per hour of play", _short(hour.gold + hour.elixir) if hour else "—",
                  loot(hour) if hour else "Needs a few attacks in a row"),
                 ("Wins (7 days)", "—" if s.win_rate is None else f"{s.win_rate:.0%}",
                  f"{s.stars:.1f} stars on average" if s.stars is not None else "")]
        compared = []
        for st in history.by_account(recent):
            a, h = st.summary, st.per_hour
            compared.append({"account": st.account, "attacks": a.attacks,
                             "won": "" if a.win_rate is None else f"{a.win_rate:.0%}",
                             "stars": "" if a.stars is None else f"{a.stars:.1f}",
                             "damage": "" if a.damage is None else f"{a.damage:.0f}%",
                             "searches": "" if a.searches is None else f"{a.searches:.1f}",
                             "per_hour": _short(h.gold + h.elixir) if h else "",
                             "dark_per_hour": _short(h.dark) if h else ""})
        latest = [{"time": f"{r.time:%b %d %H:%M}", "account": r.account,
                   "gold": f"{r.gained.gold:+,}" if r.gained else "",
                   "elixir": f"{r.gained.elixir:+,}" if r.gained else "",
                   "dark": f"{r.gained.dark:+,}" if r.gained else "",
                   "stars": "" if r.stars is None else f"{r.stars}★"} for r in reversed(rows[-15:])]
        from farmbot import tracker

        return {"version": __version__, "updated": f"{datetime.now():%H:%M:%S}", "farms": farms, "tiles": tiles,
                "accounts": compared, "recent": latest,
                "builders": tracker.panel(self.current_village(), datetime.now().timestamp())}

    def _check_for_update(self, force: bool = False) -> None:
        """Ask GitHub for a newer COCFARM in the background (see farmbot/update.py
        for how often it really asks)."""
        repo = self.config.bot.update_repo
        if self.farm > 1:  # the main window looks for updates for every farm
            return
        if not repo or self.update_busy or not (force or self.config.bot.check_updates):
            return
        if force:
            self.update_button.setEnabled(False)
            self._update_note("Asking GitHub…")

        def work() -> None:
            from farmbot import update

            self.events.put(("update", (update.check(repo, force=force), force)))

        self._spawn(work)

    def _show_update(self, check, force: bool) -> None:
        from farmbot.update import can_install

        self.update_button.setEnabled(True)
        if self.update_staged:
            return
        release = check.release
        if force or release:
            self._update_note(check.note)
        if not release:
            return
        installable = can_install() and bool(release.download)
        self.update_button.setText("Update now" if installable else "Download")
        self.update_button.setIcon(FIF.DOWNLOAD)
        new = self.update_release is None or self.update_release.version != release.version
        self.update_release = release
        if new:
            self._update_bar(f"COCFARM {release.version} is out",
                             PushButton(FIF.DOWNLOAD, "Update now" if installable else "Download"))

    def _update_bar(self, title: str, button: QAbstractButton) -> None:
        """A bar in the corner with one button, replacing the last one."""
        self._close_update_bar()
        # Built hidden and shown once the button is in: it's placed by its full width.
        self.update_bar = InfoBar(InfoBarIcon.SUCCESS, title, "", duration=-1, position=InfoBarPosition.BOTTOM_RIGHT,
                                  parent=self)
        button.clicked.connect(self._update_clicked)
        self.update_bar.addWidget(button)
        self.update_bar.show()

    def _close_update_bar(self) -> None:
        """Close the corner bar, if it's still there: its own X deletes it."""
        bar, self.update_bar = self.update_bar, None
        if bar is not None:
            try:
                bar.close()
            except RuntimeError:  # already closed with its X, and deleted
                pass

    def _update_clicked(self) -> None:
        self._close_update_bar()
        self._show_update_card()
        if self.update_staged:
            self._restart_to_update()
        elif self.update_release:
            self._download_update()
        else:
            self._check_for_update(force=True)

    def _show_update_card(self) -> None:
        """Open the tab with the update's progress, scrolled down to it (it's at the bottom)."""
        self.show_page("Advanced", "app")
        body = self.pages["Advanced"].tab_pages["app"]
        QTimer.singleShot(50, body, lambda: body.ensureWidgetVisible(self.update_card, 0, 80))

    def _download_update(self) -> None:
        import webbrowser

        from farmbot import update

        release = self.update_release
        if not update.can_install() or not release.download:
            webbrowser.open(release.url)
            return
        if self.update_busy:
            return
        self.update_busy = True
        self.update_button.setEnabled(False)
        self.update_progress.setValue(0)
        self.update_progress.show()
        self._update_note(f"Downloading COCFARM {release.version}… You can keep farming meanwhile.")

        def progress(done: int, total: int) -> None:
            self.events.put(("update_progress", (done, total)))

        def work() -> None:
            try:
                staged = update.stage(release, progress=progress)  # (only the parts that changed, when it can)
                self.events.put(("update_ready", staged))
            except update.UpdateError as exc:
                self.events.put(("update_failed", str(exc)))
            except Exception as exc:
                log.error("Update failed: %s", diag.failure(exc))
                diag.traceback_to_file(log, exc, "update")
                self.events.put(("update_failed", f"Something went wrong: {exc}"))

        self._spawn(work)

    def _show_update_progress(self, done: int, total: int) -> None:
        if total:
            self.update_progress.setValue(int(done * 100 / total))
            self._update_note(f"Downloading COCFARM {self.update_release.version}… "
                                        f"{done / 2**20:.0f} of {total / 2**20:.0f} MB")

    def _update_ready(self, staged: Path) -> None:
        self.update_busy = False
        self.update_staged = staged
        self.update_progress.hide()
        self.update_button.setEnabled(True)
        self.update_button.setText("Restart and update")
        self.update_button.setIcon(FIF.UPDATE)
        self._update_note(f"COCFARM {self.update_release.version} is downloaded. It installs when "
                                    "COCFARM restarts (about 10 seconds).")
        self._update_bar(f"COCFARM {self.update_release.version} is ready",
                         PrimaryPushButton(FIF.UPDATE, "Restart and update"))

    def _update_failed(self, message: str) -> None:
        self.update_busy = False
        self.update_progress.hide()
        self.update_button.setEnabled(True)
        self._update_note(message, BAD)

    def _restart_to_update(self) -> None:
        if self._running():  # finish the current step first, like Stop
            self._update_note("Stopping farming first…")
            self.update_button.setEnabled(False)
            self.stop()
            QTimer.singleShot(500, self, self._restart_to_update)
            return
        others = [n for n in self.children if self.farm_running(n)]
        if others:  # the update restarts COCFARM: every farm stops
            notice(InfoBarIcon.WARNING, "Switch the other farms off first",
                   "Updating restarts COCFARM. Switch farm " + ", ".join(map(str, others))
                   + " off on the Farms page, then press Restart again.", duration=8000, parent=self)
            self.update_button.setEnabled(True)
            return
        from farmbot import update

        try:
            update.install(self.update_staged, version=self.update_release.version)
        except OSError as exc:
            self._update_failed(f"Couldn't start the update: {exc}")
            return
        self.close()
        QApplication.instance().quit()

    def _update_note(self, text: str, tone=None) -> None:
        self.update_card.setContent(text)
        tint(self.update_card.contentLabel, tone)

    def _offer_carry(self) -> None:
        """A new COCFARM folder while Installed apps points to another one with
        your farms (a new release unzipped beside the old): ask to copy them here,
        on the loading card (a box only when there's no card)."""
        from PySide6.QtWidgets import QMessageBox

        from farmbot import carry

        old = carry.FOUND
        if old is None or carry.other_copy(self.config_path.resolve().parent, old) is None:
            return
        text = ("Your farms and accounts are in another COCFARM folder. Bring them over? "
                "Settings, accounts, farms, the attack log and your own pictures are copied here; "
                "that folder stays as it is.")
        answer = splash.ask(text, ["Bring them over", "Start fresh"], detail=str(old))
        if answer is None:  # no loading card: a box instead
            answer = 0 if QMessageBox.question(
                None, "COCFARM", f"{text}\n\n{old}", QMessageBox.Yes | QMessageBox.No,
                QMessageBox.Yes) == QMessageBox.Yes else 1
        if answer != 0:
            log.info("Not bringing the settings over from %s", old)
            return
        splash.message("Bringing your farms over…")
        try:
            carry.bring(old, self.config_path.resolve().parent)
        except OSError as exc:
            log.error("Couldn't bring the settings over from %s: %s", old, exc)
            if splash.ask(f"Couldn't copy everything: {exc}", ["Okay"], detail=str(old)) is None:
                QMessageBox.warning(None, "COCFARM", f"Couldn't copy everything from {old}: {exc}")
        splash.message("Building the window…")

    def _after_update(self) -> None:
        from farmbot.update import finished_install

        message = finished_install()
        if message:
            notice(InfoBarIcon.SUCCESS if message.startswith("Updated") else InfoBarIcon.WARNING, "Update", message,
                   duration=10000, parent=self)

    def _whats_new(self, force: bool = False) -> None:
        """Once after an update (or on request): what changed, in a player's words."""
        from farmbot import whatsnew

        if self.farm > 1 and not force:  # the main window tells: once is enough
            return
        notes = (whatsnew.latest() if force
                 else whatsnew.unseen(self.config_path.with_name("update.json"), first_run=self.first_run))
        if notes:
            WhatsNewDialog(notes, self).show()  # not modal: nothing waits on it

    def _test_notify(self) -> None:
        if not self._autosave():
            return
        from farmbot.notify import Notifier

        notifier = Notifier(self.config.notify)
        if not notifier.configured:
            self.notify_result.setText("Set up Telegram or Windows notifications first.")
            return
        self.notify_result.setText("Sending…")

        def work() -> None:
            ok = notifier.test()
            self.events.put(("notify", ok))

        self._spawn(work)

    def _find_telegram_chat(self) -> None:
        """Fill in the Telegram chat from the last message sent to the bot."""
        if not self._autosave():
            return
        token = self.config.notify.telegram_token.strip()
        if not token:
            self.notify_result.setText("Paste your Telegram bot token first.")
            tint(self.notify_result, BAD)
            return
        self.notify_result.setText("Asking Telegram…")

        def work() -> None:
            from farmbot.notify import telegram_chat

            try:
                self.events.put(("telegram_chat", (telegram_chat(token), "")))
            except Exception as exc:
                self.events.put(("telegram_chat", (None, str(exc))))

        self._spawn(work)

    def _show_telegram_chat(self, chat: str | None, error: str) -> None:
        if chat:
            self.telegram_chat.setText(chat)  # (saved like a typed one)
            self.notify_result.setText("✓ Found your chat: press Send a test")
            tint(self.notify_result, GOOD)
        else:
            self.notify_result.setText(f"✗ {error}: check the token" if error else
                                       "✗ No message yet: send your bot a message in Telegram, then try again")
            tint(self.notify_result, BAD)

    def _inspect_screen(self) -> None:
        if not self._autosave():
            return
        self.see_button.setEnabled(False)
        self.seen_text.setText("Taking a screenshot…")
        self.seen_text.show()

        def work() -> None:
            from farmbot.platform import open_device
            from farmbot.game import normalize_screen
            from farmbot.inspect import describe
            from farmbot.vision import Vision

            try:
                vision = Vision(self.library(), self.config.bot.threshold)
                screen = normalize_screen(open_device(self.config.device).screenshot(), vision, self.config.device.ui_scale)
                self.events.put(("seen", describe(screen, self.config, vision)))
            except Exception as exc:
                log.warning("Couldn't tell what the game shows: %s", diag.failure(exc))
                diag.traceback_to_file(log, exc)
                self.events.put(("seen", str(exc)))

        self._spawn(work)

    def _show_seen(self, result) -> None:
        self.see_button.setEnabled(True)
        if isinstance(result, str):
            self.seen_text.setText(f"✗ {result}")
            tint(self.seen_text, BAD)
            self.seen_view.hide()
            self.seen_zoom.hide()
            self.seen_full = None
            return
        lines, overlay = result
        self.seen_text.setText("\n".join(lines))
        tint(self.seen_text, None)
        self.seen_full = to_pixmap(overlay)
        self.seen_view.setPixmap(self.seen_full.scaled(860, 400, Qt.KeepAspectRatio, Qt.SmoothTransformation))
        self.seen_view.show()
        self.seen_zoom.show()

    def _zoom_seen(self) -> None:
        """Inspect the actual label pixels on a scrollable canvas."""
        from PySide6.QtWidgets import QDialog, QScrollArea

        if self.seen_full is None:
            return
        dialog = QDialog(self)
        dialog.setWindowTitle("Full-size inspection")
        scroll = QScrollArea(dialog)
        label = QLabel()
        label.setPixmap(self.seen_full)
        label.resize(self.seen_full.size())
        scroll.setWidget(label)
        scroll.setAlignment(Qt.AlignCenter)
        QVBoxLayout(dialog).addWidget(scroll)
        area = self.screen().availableGeometry()
        dialog.resize(round(area.width() * 0.9), round(area.height() * 0.85))
        dialog.show()
        for bar in (scroll.horizontalScrollBar(), scroll.verticalScrollBar()):
            bar.setValue(bar.maximum() // 2)
        dialog.exec()
        dialog.deleteLater()

    def _find_bluestacks(self) -> None:
        """Fill in what's installed: BlueStacks, every LDPlayer, and MuMu."""
        from farmbot import bluestacks, ldplayer, mumu

        lines = []
        install = bluestacks.find_install()
        current = self.instance_box.currentText()
        self.instance_box.clear()
        if install is None:
            lines.append("✗ BlueStacks 5: not installed")
        else:
            self.instance_box.addItems([i.display_name for i in install.instances])
            lines.append("✓ BlueStacks 5: installed")
        self.instance_box.setText(current)
        installs = ldplayer.find_installs()
        current = self.ldplayer_box.currentText()
        self.ldplayer_box.clear()
        self.ldplayer_box.addItems([i.name for i in installs])
        self.ldplayer_box.setText(current)
        lines.append(("✓ " + ", ".join(i.name for i in installs) + ": installed") if installs
                     else "✗ LDPlayer: not installed")
        mumu_install = mumu.find_install()
        lines.append("✓ MuMu Player: installed" if mumu_install else "✗ MuMu Player: not installed")
        self._found = {"bluestacks": install is not None, "ldplayer": bool(installs), "mumu": mumu_install is not None}
        if not any(self._found.values()):
            lines.append("Install BlueStacks 5 (bluestacks.com), LDPlayer 9 (ldplayer.net) or MuMu Player "
                         "(mumuplayer.com), then press Look again.")
        self.bluestacks_info.setText(chr(10).join(lines))
        tint(self.bluestacks_info, WARN if not any(self._found.values()) else None)

    # ------------------------------------------------------------ form state
    def collect(self) -> dict[str, Any]:
        # Every setting: those of pages not built yet as kept (and while one is being built, too).
        return {**{path: b.get() for path, b in self.bindings.items()}, **self._pending}

    def _load(self) -> None:
        self._loading = True
        self._timings = None  # (another farm's, perhaps)
        self._village_for = ()  # (and its village export)
        for path, value in form_values(self.config).items():
            if path in self.bindings:
                self.bindings[path].set(value)
            elif self._lazy or self._unbuilt_tabs():  # on a page or tab not built yet: kept as its box would give it back
                kind = BY_PATH[path].kind if path in BY_PATH else ""
                self._pending[path] = str(value) if kind in ("int", "instance") and isinstance(value, int) else value
        self._loading = False
        self._fit_search_minimums()  # this account's Town Hall's, if known and never set by hand
        self._show_army()  # (not on the form: shown from the settings)
        self._watch_army_file()  # (this account's: only a newer army in it is taken)

    def _changed(self, save: bool = True) -> None:
        if self._loading:
            return
        if getattr(self, "_changing", False):  # (a handler setting a binding comes back here)
            self._changed_again = True
            return
        self._changing = True
        try:
            self._changed_inner(save)
        finally:
            self._changing = False
        if getattr(self, "_changed_again", False):
            self._changed_again = False
            self._changed(save)

    def _changed_inner(self, save: bool = True) -> None:
        if self._loading:
            return
        self._sync_mirrors()
        form = self.collect()
        _, errors = validate(form)
        if any(path in self._pending for path in errors):
            # A mistake on a page not built yet: built now, so its red text and badge show.
            self.build_all_pages()
            return  # (each built page went through here again)
        self.has_errors = bool(errors)
        self._show_shares(form)
        if (not self._running() and self.status_now.state == "ready" and not errors
                and self.status_now.headline == "Ready to farm"):
            # What Start will do, so a quick look shows if it's set right.
            self._show_status(Status("ready", "Ready to farm", plan_summary(validate(form)[0], lines=True)))
        for path, card in self.cards.items():
            card.show_error(errors.get(path))
        for path, cards in self.mirror_cards.items():
            for card in cards:
                card.show_error(errors.get(path))
        self._show_human(form)
        if hasattr(self, "preset_error"):  # (on pages built when first opened)
            self.preset_error.setText(f"⚠  {errors['clan.donate_presets']}" if "clan.donate_presets" in errors else "")
        if hasattr(self, "hours_error"):
            self.hours_error.setText(f"⚠  {errors['schedule.active_hours']}" if "schedule.active_hours" in errors
                                     else "")
        values = validate(form)[0]
        minimums = {k: values.get(f"search.min_{k}", 0) for k in ("gold", "elixir", "dark")}
        for k, v in unreachable_minimums(minimums).items():
            path = f"search.min_{k}"
            if path not in errors:
                note = unreachable_note(k, v, values.get("search.match_any", False))
                for card in [self.cards.get(path), *self.mirror_cards.get(path, [])]:
                    if card is not None:
                        card.show_warning(note)
        self.instance_card.setVisible(form.get("device.mode") == "bluestacks")
        for path, mode in EMULATOR_ONLY.items():  # only the chosen emulator's settings
            card = self.cards[path]
            if card.isVisibleTo(card.parentWidget()) != (form.get("device.mode") == mode):
                card.setVisible(form.get("device.mode") == mode)
                group = card.parentWidget()
                while group is not None and not isinstance(group, SettingCardGroup):
                    group = group.parentWidget()
                _relayout_soon(group)
        mode = form.get("bot.mode")
        builder_mode = mode == "builder" or (mode == "auto" and (self.auto_village or form.get("bot.auto_first"))
                                             == "builder")
        start_with = self.cards["bot.auto_first"]
        if start_with.isVisibleTo(self.farm_group) != (mode == "auto"):
            start_with.setVisible(mode == "auto")
            _relayout_soon(self.farm_group)
        self.home_panel.setVisible(not builder_mode)
        self.builder_panel.setVisible(builder_mode)
        enabled: dict[int, tuple[Binding, bool]] = {}  # a control under several switches needs them all
        for controller, paths, when in self.shown:
            on = (bool(form.get(controller)) if when is True else not form.get(controller) if when is False
                  else form.get(controller) in when if isinstance(when, tuple) else form.get(controller) == when)
            for path in paths:
                card = self.cards.get(path)
                if card is not None and card.isVisibleTo(card.parentWidget()) != on:
                    card.setVisible(on)
                    group = card.parentWidget()
                    while group is not None and not isinstance(group, SettingCardGroup):
                        if isinstance(group, MoreCard):
                            QTimer.singleShot(0, group, group._adjustViewSize)
                        group = group.parentWidget()
                    if group is not None:
                        _relayout_soon(group)
        for controller, bindings, when in self.dependents:
            on = (bool(form.get(controller)) if when is True else not form.get(controller) if when is False
                  else form.get(controller) in when if isinstance(when, tuple) else form.get(controller) == when)
            for b in bindings:
                enabled[id(b)] = (b, enabled.get(id(b), (b, True))[1] and on)
        for b, on in enabled.values():
            b.enable(on)
        self._show_locked(form, values)  # after: what's locked stays greyed out
        self.start_button.setEnabled(not errors and (not self._running() or self.pause_event.is_set()))
        self._show_big_buttons()
        if form.get("bot.theme") in THEMES and form.get("bot.theme") != self._theme:
            self._apply_theme(form.get("bot.theme"))
        self._language_changed(form.get("bot.language"))
        self._show_error_places(errors)
        if not errors:
            self.save_label.setToolTip("")
            self.save_label.unsetCursor()
        if errors:
            self.save_label.setText(f"⚠ Fix {len(errors)} setting{'s' if len(errors) > 1 else ''}")
            self.save_label.setToolTip("Show me")
            self.save_label.setCursor(Qt.PointingHandCursor)
            tint(self.save_label, BAD)
            self.save_timer.stop()
        elif save:
            self.save_label.setText("Saving…")
            tint(self.save_label, MUTED)
            self.save_timer.start()

    def village_file(self, profile: str | None) -> Path:
        """Where the account's village export is kept (``farmbot/townhall.py``)."""
        if getattr(self.config, "home", None) is not None and not profile:
            return instances.resolve(self.config, townhall.VILLAGE_FILE)
        root_vpath = self.config_path.parent / townhall.VILLAGE_FILE
        if not profile:
            return root_vpath  # (farm 1: beside its settings)
        return self.profiles.village_path(profile)

    def army_file(self, profile: str | None) -> Path:
        """Where the bot keeps the account's army and army space: beside its
        village export (``farmbot/armydata.py``): as ``bot._army_file`` names it."""
        village = self.village_file(profile)
        name = village.name
        return village.with_name(name[:-len("village.json")] + "army.json" if name.endswith("village.json")
                                 else village.stem + ".army.json")

    def current_village(self) -> townhall.Village | None:
        """The export of the account these settings are for, if read."""
        profile = self.config.profiles.active or None
        vpath = self.village_file(profile)
        stamp = _stamp(vpath)
        key = (profile, str(vpath), stamp)
        if getattr(self, "_village_for", ()) != key:
            self._village_for = key
            try:
                self._village = townhall.load(vpath)
            except Exception:  # no farm folder yet
                log.debug("No village data to read yet", exc_info=True)
                self._village = None
        return self._village

    def _grey_done(self, village: townhall.Village | None) -> None:
        """Picks with nothing left to upgrade at this Town Hall (or
        Laboratory), as the bot last read the game's list: greyed out
        (``farmbot/upgradable.py``). All back once the level's gone up."""
        pickers = getattr(self, "pickers", {})
        if not pickers:
            return
        from farmbot.tasks.row_names import HOME_EQUIPMENT, PICKS

        try:
            path = upgradable.path_for(self.village_file(self.config.profiles.active or None))
        except Exception:  # no farm folder yet
            log.debug("No Build list survey to read yet", exc_info=True)
            path = None
        th, lab = upgradable.levels(village) if village else (0, 0)
        for key, which, why in (
                ("upgrade.only", "buildings", f"Nothing left to upgrade of it at Town Hall {th} for now "
                                              "(or every one is upgrading)"),
                ("upgrade.research_only", "research", f"Nothing left to research of it at Laboratory {lab} "
                                                      "for now (or it's being researched)")):
            if key in pickers:
                done = upgradable.done(path, village, which, PICKS[which])
                pickers[key].set_done(done, why)
                pickers[key].set_busy(_busy_notes(village, which, PICKS[which]))
                if which == "research":  # (maxed: nothing left at this Laboratory, of what's unlocked)
                    levels = upgradable.item_levels(village, "research", PICKS["research"])
                    shown = {n: (levels.get(n, 0), None) for n in PICKS["research"]} if village else {}
                    pickers[key].set_levels(shown, done & set(levels))
                    pickers[key].show_only(set(levels) if village else None)  # (no level: not unlocked)
        self._show_advice(village)
        if "upgrade.equipment_only" in pickers:  # (by the export's levels and each piece's last)
            levels = upgradable.item_levels(village, "equipment", PICKS["equipment"])
            maxed = upgradable.maxed_equipment(levels)
            picks = pickers["upgrade.equipment_only"]
            picks.set_done(maxed, "Maxed: at its last level, nothing left to upgrade")
            picks.set_levels({n: (lv, gamedata.equipment_max(n)) for n, lv in levels.items()}, maxed)
            picks.show_only(upgradable.owned_equipment(village, HOME_EQUIPMENT))  # (a hero not had: none of his)

    def _show_locked(self, form: dict[str, Any], values: dict[str, Any]) -> None:
        """Mark the settings this account's Town Hall hasn't unlocked yet
        (they're skipped while it plays)."""
        village = self.current_village()
        if hasattr(self, "town_hall_label"):
            self.town_hall_label.setText(townhall.describe(village))
        if hasattr(self, "builders_card"):
            self.builders_card.set_total(village.builders if village else 0)
        if hasattr(self, "builder_builders_card"):
            self.builder_builders_card.set_total(village.builder_base_builders if village else 0)
        self._show_upgrades()
        locked = townhall.locked(village)
        self._grey_locked(locked, village.town_hall if village else 0)
        self._grey_done(village)
        self._show_suggested()
        if not locked:
            return
        th = village.town_hall

        def warn(path: str, feature: str, then: str = "Skipped until then.") -> None:
            note = f"Town Hall {th}: {locked[feature]}. {then}"
            for card in [self.cards.get(path), *self.mirror_cards.get(path, [])]:
                if card is not None:
                    card.show_warning(note)

        # (the rest: greyed out, with a notice atop their tab: _grey_locked)
        if values.get("search.min_dark", 0) and "dark" in locked:
            warn("search.min_dark", "dark", "No base offers it yet: keep this at 0, or none will do.")
        if form.get("bot.mode") in ("builder", "auto") and "builder_base" in locked:
            warn("bot.mode", "builder_base", "It farms the home village until then.")

    # Per tab of the home village: feature -> the settings it greys out.
    LOCKED_PARTS = {
        "bases": {"dark": ("search.min_dark",)},
        "army": {"spells": ("attack.spells", "attack.unit_roles", "attack.spell_placement", "attack.spell_spot", "attack.quakes_per_spot",
                             "attack.quake_aim", "attack.funnel", "attack.push_lead", "attack.rage_ahead"),
                      "heroes": ("attack.hero_abilities", "attack.hero_ability_delay", "attack.ability_health",
                                 "attack.ability_max_wait", "attack.hero_walk", "attack.walk_time",
                                 "attack.walk_invisibility_health", "attack.walk_fox",
                                 "attack.walk_spear_early", "attack.warden_mode", "attack.revive_heroes"),
                      "super_troops": ("attack.super_troops",),
                      "siege": ("attack.use_siege",)},
        "village": {"dark": ("bot.collect_dark", "storage.dark")},
        "upgrades": {"research": (), "heroes": (), "pets": (), "dark": (), "wall_elixir": ()},  # (rows; dark tags; walls' Pay with)
    }
    # The same, per tab of the builder base (once it's open).
    BUILDER_LOCKED_PARTS = {
        "attacking": {"builder_heroes": ("builder.use_hero", "builder.troop_delay", "builder.first_hero",
                                         "builder.switch_hero", "builder.switch_below", "builder.hero_ability",
                                         "builder.hero_ability_after")},
    }
    LOCKED_ROWS = {"research": "research", "heroes": "hero", "pets": "pets"}
    # Single choices: feature -> (setting, its choices greyed out, the one to pick instead).
    LOCKED_CHOICES = {"builder_base": (("bot.mode", ("builder", "auto"), None),
                                       ("bot.auto_first", ("builder",), None)),
                      "wall_elixir": (("walls.use", ("elixir", "both"), "gold"),)}
    SHARED_CARDS = {"bot.collect_dark"}  # one toggle on a card with others: only it greys out

    def _grey_locked(self, locked: dict[str, str], th: int) -> None:
        """Pages, tabs and settings this Town Hall hasn't unlocked: greyed
        out, with a notice on top saying why (all back once unlocked)."""
        builder = self.pages.get("Builder base")
        if builder is not None:
            builder.show_lock(f"Not available at Town Hall {th}: {locked['builder_base']}. Everything here is "
                              "skipped until then, and it farms the home village instead."
                              if "builder_base" in locked else "")
        for name, tab in (("Home village", "clan"), ("Wars & raids", "wars"), ("Wars & raids", "raids")):
            page = self.pages.get(name)
            if page is not None and tab in page.tab_pages:
                page.tab_pages[tab].show_lock(
                    f"Not available at Town Hall {th}: {locked['clan']}. Everything here is skipped until then."
                    if "clan" in locked else "", whole=True)
        home = self.pages.get("Home village")
        if home is None:
            return
        for feature, settings in self.LOCKED_CHOICES.items():
            off = feature in locked
            for path, keys, instead in settings:
                if path not in self.bindings:
                    continue
                w = self.bindings[path].widgets[0]
                for key in keys:
                    w.items[key].setEnabled(not off)
                    w.items[key].setToolTip(f"Town Hall {th}: {locked[feature]}" if off else "")
                if off and instead and self.bindings[path].get() in keys:
                    self.bindings[path].set(instead)
                w.fader.refresh()
        dark = getattr(self, "stop_full_buttons", {}).get("dark")
        if dark is not None and "dark" in locked:
            dark.setEnabled(False)  # (the dependents may turn it back on: none do)
            dark.setToolTip(f"Town Hall {th}: {locked['dark']}")
        elif dark is not None:
            dark.setEnabled(True)
            dark.setToolTip("Stop once your dark elixir storage is full")
        when = self.pages.get("When to play")
        if when is not None:
            when.show_lock(f"Town Hall {th} hasn't unlocked these yet, so they're greyed out and skipped:\n"
                           f"•  {townhall.NAMES['dark']}: {locked['dark']} (the Dark storage below)"
                           if "dark" in locked else "")
        listing = getattr(self, "upgrade_list", None)
        folds: dict[MoreCard | None, list[bool]] = {}
        if listing is not None:  # (no dark elixir yet: its tags are faded, it isn't spent)
            listing.lock_resource("dark", "dark" in locked, f"Town Hall {th}: {locked.get('dark', '')}")
        self._grey_parts(self.pages.get("Builder base"), self.BUILDER_LOCKED_PARTS, locked, th)
        for tab, parts in self.LOCKED_PARTS.items():
            lines = []
            for feature, paths in parts.items():
                off = feature in locked
                if off:
                    lines.append(f"•  {townhall.NAMES[feature]}: {locked[feature]}")
                for path in paths:
                    if path in self.SHARED_CARDS:
                        if off and path in self.bindings:  # (the dependents turned it on just before, if they should)
                            self.bindings[path].enable(False)
                        continue
                    for card in [self.cards.get(path), *self.mirror_cards.get(path, [])]:
                        if card is not None:
                            card.setEnabled(not off)
                            folds.setdefault(_fold_of(card), []).append(off)
                row = self.LOCKED_ROWS.get(feature) if tab == "upgrades" else None
                if row and listing is not None and row in listing.rows:
                    listing.lock(row, off, f"Town Hall {th}: {locked[feature]}" if off else "")
            if tab in home.tab_pages:
                home.tab_pages[tab].show_lock(
                    f"Town Hall {th} hasn't unlocked these yet, so they're greyed out and skipped:\n"
                    + "\n".join(lines) if lines else "")
        _hide_locked_folds(folds)

    def _grey_parts(self, page, parts_by_tab: dict, locked: dict[str, str], th: int) -> None:
        """Settings of ``parts_by_tab`` greyed out while locked, with a notice atop their tab."""
        if page is None:
            return
        folds: dict[MoreCard | None, list[bool]] = {}
        for tab, parts in parts_by_tab.items():
            lines = []
            for feature, paths in parts.items():
                off = feature in locked
                if off:
                    lines.append(f"•  {townhall.NAMES[feature]}: {locked[feature]}")
                for path in paths:
                    for card in [self.cards.get(path), *self.mirror_cards.get(path, [])]:
                        if card is not None:
                            card.setEnabled(not off)
                            folds.setdefault(_fold_of(card), []).append(off)
            if tab in page.tab_pages:
                page.tab_pages[tab].show_lock(
                    f"Town Hall {th} hasn't unlocked these yet, so they're greyed out and skipped:\n"
                    + "\n".join(lines) if lines else "")
        _hide_locked_folds(folds)

    def _place_of(self, card: QWidget) -> tuple[str, str | None] | None:
        """The page (and tab) a card is on."""
        for key, page in self.pages.items():
            if isinstance(page, TabbedPage):
                for tab, body in page.tab_pages.items():
                    if body.isAncestorOf(card):
                        return key, tab
            elif page.isAncestorOf(card):
                return key, None
        return None

    def _show_error_places(self, errors: dict[str, str]) -> None:
        """A red badge on each page and tab with a mistake in it (on the side
        bar, and on the tab), so the setting can be found."""
        cards = [c for path in errors for c in [self.cards.get(path), *self.mirror_cards.get(path, [])] if c]
        places = list(dict.fromkeys(p for p in map(self._place_of, cards) if p))
        self.first_error = cards[0] if cards else None
        for card in cards:  # a mistake folded under "More" is opened, so its red text shows
            fold = _folded_in(card)
            if fold is not None:
                fold.setExpand(True)
        if places == self.error_places:
            return
        self.error_places = places
        for badge in self.error_badges:
            badge.hide()
            badge.deleteLater()
        self.error_badges = []
        for page_key in dict.fromkeys(page for page, _ in places):
            item = self.navigationInterface.widget(self.pages[page_key].objectName())
            if item is not None:
                self.error_badges.append(InfoBadge.error("!", self.navigationInterface, item,
                                                         InfoBadgePosition.NAVIGATION_ITEM))
        for page_key, tab in places:
            page = self.pages[page_key]
            if tab is not None and tab in page.tabs.items:
                item = page.tabs.items[tab]
                self.error_badges.append(InfoBadge.error("!", item.parentWidget(), item, InfoBadgePosition.TOP_RIGHT))

    def go_to_setting(self, path: str) -> None:
        """Open the page and tab of the setting ``path`` (a link in the log),
        its fold opened, scrolled to it and outlined for a moment. A
        :func:`diag.page` link opens its page and tab."""
        if path.startswith(diag.PAGE_LINK):
            name, _, tab = path[len(diag.PAGE_LINK):].partition("/")
            if name in self.pages:
                self.show_page(name, tab or None)
            return
        if path not in self.cards:  # (its page or tab not made yet)
            self.build_all_pages()
        card = self.cards.get(path)
        place = self._place_of(card) if card is not None else None
        if place is None:
            log.warning("No setting %s to open", path, extra=diag.FILE_ONLY)
            return
        page_key, tab = place
        self.show_page(page_key, tab)
        page = self.pages[page_key]
        body = page.tab_pages[tab] if tab is not None else page
        shown = []

        def show() -> None:
            if shown:
                return
            shown.append(True)
            body.ensureWidgetVisible(card, 0, 80)
            _point_at(card)

        fold = _folded_in(card)
        if fold is None:
            QTimer.singleShot(80, show)
            return
        # Folded: scrolled to once the fold has grown (and the page with it), else it's still below the view.
        fold.expandAni.finished.connect(lambda: QTimer.singleShot(60, show), Qt.SingleShotConnection)
        fold.setExpand(True)
        QTimer.singleShot(1500, show)  # (in case the fold doesn't animate)

    def _go_to_error(self) -> None:
        """Open the page and tab of the first setting with a mistake, scrolled to it."""
        card = self.first_error
        place = self._place_of(card) if card is not None else None
        if place is None:
            return
        page_key, tab = place
        self.show_page(page_key, tab)
        page = self.pages[page_key]
        body = page.tab_pages[tab] if tab is not None else page
        QTimer.singleShot(50, body, lambda: body.ensureWidgetVisible(card, 0, 80))

    def _autosave(self) -> bool:
        try:
            apply_form(self.config, self.collect())
        except ValueError:
            self._changed(save=False)
            return False
        try:
            accounts.save_active(self.config, self.config_path)
        except OSError as exc:  # (a locked file, a full disk: said, the edits kept for the next save)
            log.warning("Couldn't save the settings: %s", exc)
            self.save_label.setText("Couldn't save")
            tint(self.save_label, BAD)
            return False
        if self.farm == 1:
            self._apply_web()
        self.save_label.setText("✓ Saved")
        tint(self.save_label, MUTED)
        return True

    # ------------------------------------------------------------ bot
    def _running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self, *_, show: bool = True) -> None:
        self.save_timer.stop()
        if not self._running():
            self.full_accounts = set()  # (a new run: they're looked at again)
        if self._running():
            if self.pause_event.is_set():  # Resume
                self.pause_event.clear()
                self._show_pause_button()
                self.start_button.setEnabled(False)
                self._show_status(describe_status("Resuming"))
            return
        if self._army_reading:  # (two would drive the game at once)
            notice(InfoBarIcon.WARNING, "Can't start yet", "Your army is being read from the game: press Start "
                   "again once it's done.", duration=5000, parent=self)
            return
        if not self._autosave():
            notice(InfoBarIcon.ERROR, "Can't start yet", "A setting has a mistake: look for the red text, fix it, "
                   "then press Start again.", duration=5000, parent=self)
            return
        attacking = not self.config.search.maintain_only
        missing = catalog.missing(self.library(), required_only=True) if attacking else []
        if missing:
            self._pictures_bar(InfoBarIcon.ERROR, "A button picture is missing", "The bot finds buttons by their "
                               "pictures, and can't attack without: " + ", ".join(p.title for p in missing) + ".")
            return
        if attacking and catalog.slow_exit(self.library()):
            self._pictures_bar(InfoBarIcon.INFORMATION, "Tip", "Without the Return Home and Okay pictures the bot closes "
                               "the game to leave each battle, which takes about 30 s longer.")
        if self.config.upgrade.wake_up and self.farm == 1:
            threading.Thread(target=wakeup.cancel, daemon=True, name="wake-up").start()  # (set again on leaving)
        self.stop_event = threading.Event()
        self._stop_when_paused = False
        self.pause_event.clear()
        self._show_pause_button()
        self.session_start = time.monotonic()
        self.thread = self._spawn(self._run_bot, self.stop_event)
        self.problem = None
        self.auto_village = None
        self.run_from, self.stopped_by_you = self.stats["attacks"], False
        self._show_status(describe_status("Starting…"))
        self.start_button.setEnabled(False)
        self.stop_button.setEnabled(True)
        self._changed(save=False)
        self._show_profiles()  # picked by the bot while it runs
        if show:
            self.show_page("Dashboard")
            self._watch_view()

    def _watch_view(self) -> None:
        """The dashboard as it's best watched while farming: the base being
        scouted at the top of the window, this session under it, and the
        step-by-step log open at the bottom."""
        self._show_details(True)

        def scroll() -> None:  # once the open log is laid out and fitted
            self._fit_log()
            QTimer.singleShot(0, self, self._scroll_to_watch)
        QTimer.singleShot(0, scroll)

    def _scroll_to_watch(self) -> None:
        """The village's panel at the top of the window; remembered, so the
        view stays there while what's above it changes size."""
        page = self.pages["Dashboard"]
        panel = self.builder_panel if not self.builder_panel.isHidden() else self.home_panel
        top = panel.mapTo(page.widget(), QPoint(0, 0)).y()
        page.verticalScrollBar().setValue(max(top - WATCH_MARGIN, 0))
        self._watching = True

    def _keep_watch_view(self, *_) -> None:
        if getattr(self, "_watching", False):
            self._scroll_to_watch()

    def _hold_watch_view(self) -> None:
        """Something above the watched panels changed size: the page moves
        under the view for a moment while it's laid out again. Don't draw
        that moment; draw once the view is back on the panels."""
        if not getattr(self, "_watching", False):
            return
        viewport = self.pages["Dashboard"].viewport()
        viewport.setUpdatesEnabled(False)

        def thaw() -> None:
            self._keep_watch_view()
            viewport.setUpdatesEnabled(True)
        QTimer.singleShot(WATCH_HOLD_MS, thaw)

    def _stop_watching(self, *_) -> None:  # scrolled by hand: leave the page where it's put
        self._watching = False

    def _fit_log(self) -> None:
        """The open log fills the window under the village's panels, scrolled
        to the top, and is never taller than the window: its whole box shows
        at once, whatever the window's size."""
        self._log_fit_due = False
        if self.log_view.isHidden():
            return
        page = self.pages["Dashboard"]
        panel = self.builder_panel if not self.builder_panel.isHidden() else self.home_panel
        top = panel.mapTo(page.widget(), QPoint(0, 0)).y()
        log_top = self.log_view.mapTo(page.widget(), QPoint(0, 0)).y()
        window = page.viewport().height() - 2 * WATCH_MARGIN
        room = window - (log_top - top)
        height = max(min(LOG_MIN, window), min(room, window))
        if height != self.log_view.height() or self.log_view.minimumHeight() != height:
            lines = self.log_view.verticalScrollBar()
            at_end = lines.value() >= lines.maximum() - 2
            self.log_view.setFixedHeight(max(height, 40))
            if at_end:  # following the newest lines: still on them at the new height
                QTimer.singleShot(0, lines, lambda: lines.setValue(lines.maximum()))

    def _fit_log_soon(self) -> None:
        if not getattr(self, "_log_fit_due", False):
            self._log_fit_due = True
            QTimer.singleShot(0, self, self._fit_log)

    def _when_builders_busy(self, group) -> None:
        """Upgrades: what it does once every builder and laboratory is busy,
        one choice for the two settings behind it (upgrade.pause_when_idle,
        upgrade.wake_up)."""
        w = SegmentedWidget()
        w.setFixedWidth(3 * 130)
        busy = bind_segments(w, {"farm": "Keep farming", "pause": "Close the game", "close": "Close COCFARM"})

        def one(value: str) -> Binding:
            def set_(on: Any) -> None:
                if on:
                    busy.set(value)
                elif busy.get() == value:
                    busy.set("farm")
            return Binding(lambda: busy.get() == value, set_, busy.connect, [w])

        self._bind("upgrade.pause_when_idle", one("pause"))
        self._bind("upgrade.wake_up", one("close"))
        was = {"close": False}

        def chosen() -> None:  # Close COCFARM picked or left: its wake-up in Windows follows
            now = busy.get() == "close"
            if now != was["close"]:
                was["close"] = now
                self._wake_switched(now)

        busy.connect(chosen)
        busy.after_set(chosen)  # (set by the program too, as the switch it replaces did)
        card = self._card(group, "upgrade.wake_up", FIF.PAUSE, "When every builder is busy",
                          "Keep farming: it farms on. Close the game: until the first upgrade is done. Close "
                          "COCFARM: the game, the emulator and COCFARM close, and Windows opens them again when the "
                          f"first upgrade is done (task \"{wakeup.TASK}\"); it farms just until it can pay for the "
                          "next one. Needs the village data.", w)
        self.cards["upgrade.pause_when_idle"] = card

    def _wake_switched(self, on: bool) -> None:
        """Close between upgrades: on, the emulator is opened by COCFARM (it
        wakes to none otherwise); off, the wake-up set in Windows goes."""
        if on:
            if self.config.device.mode in EMULATORS:
                self._set_value("device.launch_emulator", True)  # (kept for its page if that isn't built)
        else:
            threading.Thread(target=wakeup.cancel, daemon=True, name="wake-up").start()

    def _close_for_wake(self) -> None:
        """Closed between upgrades: the emulator (if COCFARM opens it) and
        COCFARM close, unless another farm still plays."""
        hub = self.hub or self
        if self._running() or any(w._running() for w in hub.farm_windows().values() if w is not self):
            log.info("Close between upgrades: another farm is playing, so COCFARM stays open")
            return
        device = self.config.device

        def close_then_quit() -> None:
            if device.mode in EMULATORS and device.launch_emulator:
                from farmbot.bluestacks import close_emulator

                try:
                    close_emulator(device)
                except Exception as exc:
                    log.info("Couldn't close the emulator: %s", exc)
            self.events.put(("call", hub.close))

        log.info("Close between upgrades: closing the emulator and COCFARM")
        self._spawn(close_then_quit)

    def start_on_wake(self) -> None:
        """Opened by Windows (Close COCFARM between upgrades): farm 1 starts
        by itself, unless the setting went off meanwhile or it's playing."""
        if self._running():
            return
        if not (self.config.upgrade.wake_up and (self.config.upgrade.enabled or self.config.builder.upgrade)):
            log.info("Opened for the next upgrade, but Close COCFARM between upgrades is off: not starting")
            return
        log.info("Opened by Windows for the next upgrade: starting")
        self.start()

    def listen_for_wake(self) -> None:
        """A COCFARM opened by Windows while this one is open hands the
        start over to it (one COCFARM, one bot on the emulator). Never keeps
        the window from opening: without Qt's networking (a build missing
        it, as 1.9.0) a second COCFARM just opens beside this one."""
        try:
            from PySide6.QtNetwork import QLocalServer
        except ImportError as exc:
            log.warning("Can't listen for a second COCFARM opening (%s)", exc)
            return

        from farmbot.gui_wake import wake_pipe

        server = QLocalServer(self)
        if not server.listen(wake_pipe()):
            QLocalServer.removeServer(wake_pipe())  # (left by one that crashed)
            server.listen(wake_pipe())

        def came() -> None:
            sock = server.nextPendingConnection()
            if sock is not None:
                sock.disconnected.connect(sock.deleteLater)
                QTimer.singleShot(0, self, self.start_on_wake)

        server.newConnection.connect(came)
        self._wake_server = server
        self._listen_for_show()

    def _listen_for_show(self) -> None:
        """COCFARM opened again on these settings (a second click on its
        icon): this window comes to the front, and that one closes (two
        would play the same farms)."""
        from PySide6.QtNetwork import QLocalServer

        from farmbot.gui_wake import show_pipe

        name = show_pipe(self.config_path.parent)
        server = QLocalServer(self)
        if not server.listen(name):
            QLocalServer.removeServer(name)  # (left by one that crashed)
            server.listen(name)

        def came() -> None:
            sock = server.nextPendingConnection()
            if sock is not None:
                sock.disconnected.connect(sock.deleteLater)
                log.info("COCFARM was opened again: showing this window instead")
                QTimer.singleShot(0, self, self.bring_up)

        server.newConnection.connect(came)
        self._show_server = server

    def bring_up(self) -> None:
        """To the front, out of the taskbar if minimised."""
        if self.isMinimized() or not self.isVisible():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def stop_soon(self) -> None:
        """Switch off (the Farms page's switch, closing a farm's window): stop
        once the current action is done, never in the middle of a battle."""
        if self.stop_event is None or not self._running() or self.stop_event.is_set():
            return
        if self.pause_event.is_set() and self.status_now.state == "paused":  # waiting at a safe point already
            self.stop()
            return
        self._stop_when_paused = True
        if not self.pause_event.is_set():
            self.stop()
        self._show_status(describe_status("Switching off after the current action…"))

    def switching_off(self) -> bool:
        return self._running() and (self._stop_when_paused or bool(self.stop_event and self.stop_event.is_set()))

    def stop_now(self) -> None:
        """Stop straight away (the Farms page's switch, closing a farm's window)."""
        if self.stop_event is None or not self._running() or self.stop_event.is_set():
            return
        if not self.pause_event.is_set():
            self.stop()
        self.stop()

    def stop(self) -> None:
        """First press: pause once the current action is done. Second
        press (the button is red by then): stop now, even mid-battle."""
        if not (self.stop_event and self._running()):
            return
        if not self.pause_event.is_set():
            self.pause_event.set()
            self._show_stop_now_button()
            self.start_button.setText("Resume")
            self.start_button.setIcon(FIF.PLAY)
            self.start_button.setToolTip("Carry on farming (F5)")
            self.start_button.setEnabled(True)
            self._show_status(describe_status("Pausing after the current action…"))
        else:
            self.stop_event.set()
            self.stopped_by_you = True
            self.stop_button.setEnabled(False)
            self.start_button.setEnabled(False)
            self._show_status(describe_status("Stopping now…"))

    def _show_pause_button(self) -> None:
        self.stop_button.setText("Pause")
        self.stop_button.setIcon(FIF.PAUSE)
        self.stop_button.setToolTip("Pause once the current action is done (Esc)")
        if self.stop_button.property("red"):
            self.stop_button.setProperty("red", False)
            setCustomStyleSheet(self.stop_button, "", "")
        self.start_button.setText("Start")
        self.start_button.setToolTip("Start farming (F5)")

    def _show_stop_now_button(self) -> None:
        self.stop_button.setText("Stop now")
        self.stop_button.setIcon(FIF.CLOSE)
        self.stop_button.setToolTip("Stop straight away, even in the middle of a battle (Esc)")
        red = ("PushButton { background: #c42b1c; color: white; border: 1px solid #a3261a; }"
               "PushButton:hover { background: #d13438; }"
               "PushButton:pressed { background: #a3261a; color: rgba(255,255,255,0.8); }")
        self.stop_button.setProperty("red", True)
        setCustomStyleSheet(self.stop_button, red, red)

    def _pictures_bar(self, icon: InfoBarIcon, title: str, text: str) -> None:
        go = PushButton("Open Pictures")
        bar = notice(icon, title, text, duration=8000, parent=self, button=go)
        go.clicked.connect(lambda: (self.show_page("Advanced", "pictures"), bar.close()))

    def _run_bot(self, stop_event: threading.Event) -> None:
        from farmbot.bot import Bot
        from farmbot.bluestacks import (close_emulator, emulator_closed, no_unowned_players,
                                       open_device_retrying, restart_emulator)
        from farmbot.platform import open_device
        from farmbot.game import Game
        from farmbot.vision import TemplateLibrary, Vision

        from farmbot.game import Stopped

        from farmbot import claims
        from farmbot.device import DeviceError

        device_cfg = self.config.device
        if device_cfg.mode == "bluestacks":
            device_cfg = copy.copy(device_cfg)  # keep the claimed binding until this worker exits
        instances.active[self.farm] = device_cfg  # other farms leave its emulator alone
        instance = claims.instance_name(device_cfg)
        instances.hooks[self.farm] = {"status": lambda s: self.events.put(("status", s)),
                                      "moved": lambda was, now: self.events.put(("moved", (was, now))),
                                      "stopped": stop_event.is_set}
        # Close between upgrades: COCFARM's own farm only (Windows opens COCFARM with it), and with the
        # emulator opened by COCFARM (else it'd wake to no emulator); otherwise it waits with COCFARM open.
        wakes = (self.farm == 1 and not self.separate
                 and (device_cfg.mode not in EMULATORS or device_cfg.launch_emulator))
        if self.config.upgrade.wake_up and (self.config.upgrade.enabled or self.config.builder.upgrade) and not wakes:
            log.info("Close between upgrades: %s, so it waits with COCFARM open instead",
                     "only farm 1 closes COCFARM" if self.farm != 1 or self.separate
                     else "Open the emulator automatically is off")

        # The limit on open emulators, any mix of them: only ones COCFARM opens (and so can close).
        farms = ((self.hub or self).farm_queue
                 if device_cfg.mode in EMULATORS and device_cfg.launch_emulator else None)
        holding = False  # a slot: this farm's emulator is (or may be) open
        close_instance = partial(close_emulator, only_instance=True)

        def capped_bluestacks() -> bool:
            return device_cfg.mode == "bluestacks" and farms is not None and bool(farms.limit)

        def connect(restart: bool = False):
            if capped_bluestacks():
                if restart:
                    close_instance(device_cfg)
                return open_device_retrying(device_cfg, closer=close_instance)
            if restart:
                return restart_emulator(device_cfg)
            return open_device(device_cfg, retry=True)

        def say_paused() -> None:  # (what Stop waits to hear before switching the farm off)
            self.events.put(("status", "Paused by you: press Resume to carry on"))

        def say_startup_hold() -> None:
            log.warning("Waiting for a verified BlueStacks inventory with no unowned players")
            self.events.put(("status", " ".join((tr("Close"), "BlueStacks"))))

        def take_turn() -> None:
            nonlocal holding
            if farms is None or holding:
                return
            if not farms.acquire(self.farm, stop_event, self.pause_event,
                                 lambda: self.events.put(("status", "Queued: waiting for a free emulator slot")),
                                 say_paused, on_startup_hold=say_startup_hold,
                                 startup_ready=no_unowned_players if device_cfg.mode == "bluestacks" else None):
                raise Stopped()
            holding = True

        def end_turn() -> None:
            """Close the emulator and free the slot (kept if it couldn't be closed)."""
            nonlocal holding
            if not holding:
                return
            try:
                close_instance(device_cfg)
            except Exception as exc:
                if device_cfg.mode != "bluestacks":
                    raise
                emulator = instances.describe(device_cfg)
                log.warning("Emulator slot held until exit is confirmed: %s (%s)", emulator, exc)
                self.events.put(("status", " ".join((tr("Close"), emulator))))
                while not emulator_closed(device_cfg):
                    if stop_event.wait(1):  # Stop ends the farm: its slot is freed as it finishes
                        raise Stopped() from None
            holding = False
            farms.release(self.farm)

        def hand_off(bot, seconds: float) -> bool:
            if farms is None or not farms.limit or not holding or (not seconds and not farms.should_yield(self.farm)):
                return False
            log.info("Closing the emulator to give another farm a turn")
            if not seconds:
                self.events.put(("status", "Queued: giving another farm a turn"))
            end_turn()
            end, paused = time.monotonic() + seconds, False
            while time.monotonic() < end or bot.pause_reason():  # (outside playing hours: closed till then)
                if self.pause_event.is_set() and not paused:
                    say_paused()
                paused = self.pause_event.is_set()
                if stop_event.wait(HAND_OFF_POLL):
                    raise Stopped()
            take_turn()
            self.events.put(("status", "Connecting to the device…"))
            bot.use_device(connect())
            bot.ensure_game_running()
            return True

        def attempt() -> None:
            take_turn()
            self.events.put(("status", "Connecting to the device…"))
            device = connect()
            instances.connected.add(self.farm)
            vision = Vision(TemplateLibrary(self.config.bot.templates), self.config.bot.threshold)
            game = Game(device, vision, stop_event=stop_event, ui_scale=self.config.device.ui_scale,
                        window_scale=self.config.device.window_scale,
                        picture_scales=self.config.device.picture_scales)
            bot = Bot(game, self.config,
                      on_status=lambda s: self.events.put(("status", s)),
                      on_base=lambda loot, ok: self.events.put(("base", (loot, ok, game.screen))),
                      on_resources=lambda loot: self.events.put(("resources", loot)),
                      on_suggestion=lambda found: self.events.put(("ai_suggestion", found)),
                      on_attack=lambda record: self.events.put(("attack", record)),
                      on_builder=lambda battle: self.events.put(("builder", battle)),
                      on_storage_max=lambda village, maxes: self.events.put(("storage_max", (village, maxes))),
                      on_account=self._account_from_bot,
                      on_switch_list=lambda names, whole, full: self.events.put(("switch_list", (names, whole, full))),
                      reread_switch_list=self.reread_switch_list,
                      read_army=self.read_army,
                      on_village=lambda name, v: self.events.put(("village", (name, v))),
                      village_path=self.village_file,
                      supercell_ids=profiles.supercell_ids if (profiles := getattr(self, "profiles", None)) else None,
                      pause_event=self.pause_event,
                      reopen_device=(lambda: connect(restart=True)) if device_cfg.mode in EMULATORS else None,
                      schedule_wake=wakeup.schedule if wakes else None,
                      hand_off=lambda seconds: hand_off(bot, seconds))
            self._active_bot = bot
            try:
                bot.run()
            finally:
                last_scan = getattr(game, "tactical_scan", None)
                if last_scan is not None:
                    self._last_tactical_scan = last_scan.to_dict()
                self._active_bot = None
            if bot.left_until is not None:
                self.events.put(("left", bot.left_until))

        restarts: list[float] = []  # when this farm was started again by itself
        try:
            elsewhere = claims.claim(instance, self.farm)
            if elsewhere is not None:  # another COCFARM program's farm plays it (two would fight over it)
                raise DeviceError(f"{instances.describe(device_cfg)} is played by farm {elsewhere} in another "
                                  "COCFARM window: stop it there first, or give this farm another instance")
            while True:
                try:
                    attempt()
                    break
                except Stopped:
                    raise
                except Exception as exc:  # shown in the window instead of a silent thread death
                    log.error("Bot stopped: %s", exc)
                    log.info("Bot stopped by %s", diag.failure(exc), extra=diag.FILE_ONLY)
                    diag.traceback_to_file(log, exc, "bot stopped")
                    now = time.monotonic()
                    wait = restart_wait(exc, restarts, now)
                    rolling = False
                    if wait is None:
                        if restart_wait(exc, [], now) is None:
                            self.events.put(("error", str(exc)))
                            break
                        rolling = True
                        wait = _rolling_restart_wait(exc)
                        log.warning("Reached %d restarts in window; continuing with %ds cooldown",
                                    RESTARTS_MOST, wait)
                    if holding and farms.limit:  # (a queued farm can play while this one waits)
                        try:
                            end_turn()
                        except Exception as close:
                            log.info("Couldn't close the emulator: %s", close)
                    if not self._wait_to_restart(stop_event, wait, exc):
                        break
                    restarts.append(time.monotonic())
                    if rolling:
                        log.warning("Starting the farm again (24x7 recovery cooldown %dm)", max(1, wait // 60))
                    else:
                        log.warning("Starting the farm again (%d of %d)", len(restarts), RESTARTS_MOST)
                    if capped_bluestacks():
                        end_turn()  # no-op if the slot was already released before waiting
                    elif device_cfg.mode in EMULATORS and device_cfg.launch_emulator and _needs_emulator_restart(exc):
                        try:
                            close_emulator(device_cfg)  # (a fresh start: it may be what went wrong)
                        except Exception as close:
                            log.info("Couldn't close the emulator: %s", close)
        except Stopped:  # Stop pressed while it waited for another farm
            pass
        except Exception as exc:  # shown in the window instead of a silent thread death
            log.error("Bot stopped: %s", exc)
            log.info("Bot stopped by %s", diag.failure(exc), extra=diag.FILE_ONLY)
            diag.traceback_to_file(log, exc, "bot stopped")
            self.events.put(("error", str(exc)))
        finally:
            if holding and farms.limit:  # its emulator closes, so a queued farm can open its own
                try:
                    end_turn()
                except Exception as exc:
                    log.warning("Couldn't close the emulator: %s", exc)
            if holding:
                farms.release(self.farm)
            instances.active.pop(self.farm, None)
            instances.connected.discard(self.farm)
            instances.hooks.pop(self.farm, None)
            account = instances.accounts_playing.pop(self.farm, None)
            if account:
                claims.release(claims.account_name(account))
            claims.release(instance)
            self.events.put(("finished", None))

    def _wait_to_restart(self, stop_event: threading.Event, seconds: float, exc: Exception) -> bool:
        """Wait before starting the stopped farm again, saying how long on its
        card (and notifications). False if Pause or Stop was pressed meanwhile
        (either ends the farm: there's no game to pause)."""
        from farmbot.notify import Notifier

        minutes = max(1, round(seconds / 60))
        log.warning("Starting the farm again in %d minutes", minutes)
        notifier = Notifier(self.config.notify)
        notifier.who = notifier.who or self.config.profiles.active
        notifier.send(f"Farm {self.farm}: starting again in {minutes} min",
                      f"It stopped ({str(exc)[:300]}); COCFARM restarts the emulator and carries on.",
                      "on_stopped", "info")
        end, said = time.monotonic() + seconds, None
        while (left := end - time.monotonic()) > 0:
            minutes = max(1, round(left / 60))
            if minutes != said:
                said = minutes
                self.events.put(("status", f"Starting again in {minutes} min after a problem: "
                                           f"{explain(str(exc), self._emulator_name()).title}"))
            if stop_event.wait(min(1.0, left)) or self.pause_event.is_set():
                log.info("Not starting again: stopped")
                return False
        return True

    def _moved_instance(self, was: int, now: int) -> None:
        """The farm was copied to another LDPlayer instance (its old one shared
        a port with another farm's): kept in its settings and shown."""
        path = "device.ldplayer_index"  # shown from 1; a page not built yet keeps it as its box's text
        self._set_value(path, now + 1 if path in self.bindings else str(now + 1))
        self.config.device.ldplayer_index = now
        self._autosave()
        self.scan_emulators()  # the new instance (and the spare) listed on the Farms page
        old = instances.Choice(str(was), f"{was + 1}", "ldplayer", self.config.device.ldplayer)
        delete = None
        if instances.can_delete(old):  # (the emulator's first instance can't be)
            delete = PushButton(f"Delete instance {was + 1}")
            delete.clicked.connect(lambda: (self.hub or self).delete_instance(old))
        notice(InfoBarIcon.INFORMATION, f"Farm {self.farm} moved to instance {now + 1}",
               f"Its instance {was + 1} had the same connection port as another farm's, so COCFARM copied it "
               f"(with the game and its login) to instance {now + 1}, which has a port of its own. Instance "
               f"{was + 1} isn't needed any more: deleting it frees its disk space.",
               duration=30000, parent=self._shown(), button=delete)

    def _test_connection(self) -> None:
        if not self._autosave():
            return
        self.device_result.setText("Connecting… (opening the emulator can take a minute)")
        tint(self.device_result, MUTED)
        self.fix_card.hide()
        self.test_button.setEnabled(False)
        name = self._emulator_name()
        for label in (self.game_installed, self.game_logged_in):
            label.setText("Checking…")
            tint(label, MUTED)

        def work() -> None:
            from farmbot import gamecheck
            from farmbot.platform import open_device
            from farmbot.game import Game
            from farmbot.vision import Vision

            try:
                device = open_device(self.config.device)
                h, w = device.screenshot().shape[:2]
                self.events.put(("device", (True, f"✓ Connected to {name}")))
            except Exception as exc:
                log.warning("Couldn't connect: %s", diag.failure(exc))
                self.events.put(("device", (False, str(exc))))
                self.events.put(("game", (None, None)))
                return
            try:
                package = self.config.device.package
                if not gamecheck.installed(device, package):
                    self.events.put(("game", (False, False)))
                    return
                self.events.put(("game", (True, None)))
                game = Game(device, Vision(self.library(), self.config.bot.threshold),
                            ui_scale=self.config.device.ui_scale, window_scale=self.config.device.window_scale,
                            picture_scales=self.config.device.picture_scales)
                self.events.put(("game", (True, gamecheck.logged_in(game, package))))
            except Exception as exc:
                log.warning("Couldn't check the game: %s", diag.failure(exc))
                self.events.put(("game", (None, None)))

        self._spawn(work)

    def _emulator_name(self) -> str:
        return {"bluestacks": "BlueStacks", "ldplayer": "LDPlayer", "mumu": "MuMu Player"}.get(
            self.config.device.mode, "the emulator")

    def _show_device(self, ok: bool, message: str) -> None:
        if ok:
            self.device_result.setText(message)
            tint(self.device_result, GOOD)
            self._onboarding_check()
            return
        problem = explain(message, self._emulator_name())
        self.device_result.setText(f"✗ {problem.title}")
        tint(self.device_result, BAD)
        self.device_result.setToolTip(problem.details)
        self._show_fix(problem.why, problem.action, problem.action_text)
        self.test_button.setEnabled(True)
        self._onboarding_check()

    def _show_fix(self, text: str, action: str, button: str) -> None:
        self.fix_card.help_text = text  # survives the error/explanation refresh
        self.fix_card.setContent(text)
        tint(self.fix_card.contentLabel, WARN)
        self.fix_action = action
        self.fix_button.setText(button)
        self.fix_card.show()

    def _show_game(self, installed: bool | None, logged_in: bool | None) -> None:
        def show(label: QLabel, state: bool | None, yes: str, no: str, pending: str) -> None:
            text, colour = (pending, MUTED) if state is None else (yes, GOOD) if state else (no, BAD)
            label.setText(text)
            tint(label, colour)

        show(self.game_installed, installed, "✓ Installed", "✗ Not installed", "Couldn't check")
        if installed is False:
            show(self.game_logged_in, False, "", "✗ Install the game first", "")
            self._show_fix("Clash of Clans isn't installed in the emulator. Open the Play Store in the emulator, "
                           "install it, sign in, then check again.", "retry", "Check again")
        else:
            show(self.game_logged_in, logged_in, "✓ Signed in (the village loaded)",
                 "✗ The village didn't load", "Checking…" if installed else "Couldn't check")
            if logged_in is False:
                self._show_fix("Open Clash of Clans in the emulator and sign in. If it's open, close any window "
                               "covering the village, then check again.", "retry", "Check again")
        if not (installed and logged_in is None):  # (installed, still looking at the village: not done yet)
            self.test_button.setEnabled(True)
        if installed and logged_in:
            self.fix_card.hide()
            self.check_passed = True
        self._onboarding_check()

    def _onboarding_check(self) -> None:
        """The connection check's result, shown in the onboarding too while it's open."""
        if self.onboarding_dialog is not None:
            self.onboarding_dialog.show_check()

    # ------------------------------------------------------------ events
    def _show_status(self, status: Status) -> None:
        """Show what the bot is doing: the title bar chip and the Dashboard's big panel."""
        self.status_now = status
        fg, bg = STATES[status.state]
        chip = f"{status.symbol}  {tr(status.word)}"
        if self.state_chip.text() != chip:  # (a new state: let it show)
            _fade_in(self.state_chip, 260, 0.25)
        self.state_chip.setText(chip)
        self.state_chip.setStyleSheet(f"color: {fg}; background: {bg}; border-radius: 11px; padding: 3px 12px; "
                                      "font-weight: 600;")
        self.status_label.setText(status.headline)
        self.status_label.setToolTip(status.detail)
        self.big_state.setText(chip)
        strip = "#6b7280" if status.state in ("ready", "stopped") else bg  # (their chips' grey: too faint here)
        self.state_strip.setStyleSheet(f"background: {strip}; border-radius: 2px;")
        self.big_headline.setText(status.headline)
        lines, hint = status.detail.split("\n"), ""
        if status.state == "ready" and len(lines) > 1:
            hint = lines.pop()  # (plan_summary ends its lines with "Press Start (F5).")
            # A short plan stays in one column: split, its last line sat alone mid-card.
            half = (len(lines) + 1) // 2 if len(lines) >= 4 else len(lines)
            self.big_detail.setText("\n".join(lines[:half]))
            self.big_detail2.setText("\n".join(lines[half:]))
        else:
            self.big_detail.setText(status.detail)
            self.big_detail2.setText("")
        self.big_detail.setVisible(bool(status.detail))
        self.big_detail2.setVisible(bool(self.big_detail2.text()))
        self.big_hint.setText(hint)
        self.big_hint.setVisible(bool(hint))
        if status.state not in ("running", "attacking"):
            self.big_trouble.hide()
        self._show_big_buttons()

    def _stopped_status(self) -> Status:
        """Why the run ended, when, and what it did: a returning player sees
        at a glance whether it stopped by itself."""
        attacks = self.stats["attacks"] - self.run_from
        played = f"Stopped at {time.strftime('%H:%M')} after {attacks} attack{'s' * (attacks != 1)}."
        status = self.status_now
        if self.stopped_by_you:
            return Status("stopped", "Stopped by you", f"{played} Press Start to go again.")
        if status.state == "stopped" and status.headline != "Stopped":  # it said why: storage full, attacks played
            return Status("stopped", status.headline, f"{played} {status.detail}")
        return Status("stopped", "Stopped", f"{played} Press Start to go again.")

    def _show_problem(self, problem: Problem) -> None:
        self.problem = problem
        self._show_status(Status("problem", problem.title, problem.why))
        self.big_trouble.setText(f"Technical details: {problem.details}")
        tint(self.big_trouble, MUTED)
        self.big_trouble.show()
        fix = PushButton(problem.action_text)
        bar = notice(InfoBarIcon.ERROR, problem.title, problem.why, duration=10000, parent=self, button=fix)
        fix.clicked.connect(lambda: (self._do_fix(problem.action, retry=self.start), bar.close()))

    def _show_big_buttons(self) -> None:
        """The Dashboard's big buttons follow the state: Start, Pause, Resume/Stop now, or the fix for a problem."""
        if not hasattr(self, "big_primary"):
            return
        running, paused = self._running(), self.pause_event.is_set()
        if running and paused:
            primary, secondary = "Resume", "Stop now"
        elif running:
            primary, secondary = "Pause", ""
        elif self.status_now.state == "problem" and self.problem:
            primary = self.problem.action_text
            secondary = "Show the log" if self.problem.action == "retry" else "Start again"
        else:
            primary, secondary = "Start", ""
        self.big_primary.setText(primary)
        self.big_primary.setProperty("english", primary)  # (what it does, whatever the language shown)
        self.big_primary.setToolTip({"Start": "Start farming (F5)", "Pause": "Pause once the current step is done (Esc)",
                                     "Resume": "Carry on farming (F5)"}.get(primary, ""))
        self.big_primary.setEnabled(primary not in ("Start", "Resume") or self.start_button.isEnabled())
        self.big_secondary.setText(secondary)
        self.big_secondary.setProperty("english", secondary)
        # Start, Pause, Resume and Stop now are in the title bar: here only a problem's fix.
        fixing = self.status_now.state == "problem" and self.problem is not None and not running
        self.big_primary.setVisible(fixing)
        self.big_secondary.setVisible(fixing and bool(secondary))

    def _big_primary_clicked(self) -> None:
        text = self.big_primary.property("english") or self.big_primary.text()
        if text in ("Start", "Resume"):
            self.start()
        elif text == "Pause":
            self.stop()
        elif self.problem:
            self._do_fix(self.problem.action, retry=self.start)

    def _big_secondary_clicked(self) -> None:
        text = self.big_secondary.property("english") or self.big_secondary.text()
        if text == "Stop now":
            self.stop()
        elif text == "Start again":
            self.start()
        elif text == "Show the log":
            self._show_details(True)

    def _language_changed(self, code: str | None) -> None:
        """A new language picked: it shows once COCFARM restarts. A bar says
        so in that language, with a button that restarts it (told once per pick)."""
        shown = getattr(self, "_language_told", i18n.current())
        if not code or code == shown:
            return
        self._language_told = code
        self._close_language_bar()
        if code == i18n.current() or not self.isVisible():
            return
        button = PrimaryPushButton(FIF.SYNC, i18n.speak(code, "Restart"))
        button.clicked.connect(self._restart_for_language)
        self.language_bar = notice(InfoBarIcon.INFORMATION, i18n.speak(code, "Language"),
                                   i18n.speak(code, "COCFARM shows in this language once it restarts."), -1,
                                   self, button)

    def _close_language_bar(self) -> None:
        bar, self.language_bar = getattr(self, "language_bar", None), None
        if bar is not None:
            try:
                bar.close()
            except RuntimeError:  # already closed with its X, and deleted
                pass

    def _restart_for_language(self) -> None:
        """COCFARM closes and opens again, in the language picked."""
        if self._running() or any(self.farm_running(n) for n in self.children):  # (closing stops every farm)
            notice(InfoBarIcon.WARNING, "Stop farming first",
                   "Restarting COCFARM stops every farm. Stop them, then press Restart again.", 8000, self)
            return
        from farmbot import update

        self._close_language_bar()
        self._flush_save()
        try:
            update.restart()
        except OSError as exc:
            notice(InfoBarIcon.ERROR, "Couldn't restart", f"Close COCFARM and open it again. ({exc})", 8000, self)
            return
        self.close()
        QApplication.instance().quit()

    def _apply_theme(self, name: str) -> None:
        global _setting_theme
        self._theme = name
        theme = {"auto": Theme.AUTO, "light": Theme.LIGHT, "dark": Theme.DARK}[name]
        if qconfig.get(qconfig.themeMode) != theme:  # the same theme again would only restyle every widget (seconds)
            _setting_theme = True  # setTheme restyles every widget itself, after its themeChanged
            try:
                setTheme(theme)
            finally:
                _setting_theme = False
        self._theme_changed()

    def _theme_changed(self) -> None:
        """Recolour everything coloured by hand for the theme now showing."""
        _sync_accent()
        fill_behind(self)
        qss = _stacked_qss(isDarkTheme())
        if hasattr(self, "stackedWidget"):
            self.stackedWidget.setStyleSheet(qss)
        if hasattr(self, "aurora_dock"):
            self.aurora_dock.setStyleSheet(qss)
        self.update()
        retint()
        if hasattr(self, "big_state"):
            self._show_status(self.status_now)
            self._verdict(self._verdict_kind)
        if hasattr(self, "history_chart"):
            self._show_history()
        if hasattr(self, "picture_list") and self.picture_list.count():
            self._refresh_pictures(keep=self.selected_picture().name)

    def _verdict(self, kind: str) -> None:
        self._verdict_kind = kind
        text, fg, bg = {"wait": ("Waiting for a base", MUTED, SUBTLE),
                        "attack": ("ATTACK", "#0b2e13", GOOD),
                        "skip": ("Skip", MUTED, SUBTLE)}[kind]
        self.verdict.setText(text)
        tint(self.verdict, fg, f"background: {bg}; border-radius: 14px; padding: 6px 18px; font-weight: 700;")

    def _poll(self) -> None:
        if splash.leaving():  # (the scan's farm list, log lines: after the card has gone, or it pauses)
            return
        try:
            while True:
                kind, data = self.events.get_nowait()
                if kind == "log":
                    self._append_log(*data)
                    level, line = data[:2]
                    if level >= logging.ERROR and "Cycle failed" in line and self._running():
                        # The bot carries on by itself; say so, in plain words.
                        problem = explain(line.split(": ", 2)[-1], self._emulator_name())
                        self.big_trouble.setText(f"⚠  Last round didn't work: {in_sentence(problem.title)}. "
                                                 "It's trying again.")
                        tint(self.big_trouble, WARN)
                        self.big_trouble.show()
                elif kind == "status":
                    if data.startswith("Attacking (builder base): base"):
                        self._bb_stage("Second base" if data.endswith("2") else "First base")
                    status = describe_status(data)
                    if self._stop_when_paused and data.startswith("Paused by you"):  # at a safe point: off now
                        self.stop()
                    if data.startswith("Storage full: switching to the "):
                        self.auto_village = "builder" if data.endswith("builder base") else "home"
                        self._changed(save=False)  # the Dashboard shows that village's panel
                    if data.startswith("Stopped: storage full"):
                        notice(InfoBarIcon.SUCCESS, status.headline, status.detail, duration=-1, parent=self)
                    if data.startswith(("Attack ", "Searching")):
                        self.big_trouble.hide()  # a round went through: earlier trouble is over
                    self._show_status(status)
                    if data.endswith("done"):
                        self.stats["attacks"] += 1
                        self._update_stats()
                elif kind == "base":
                    self._show_base(*data)
                elif kind == "resources":
                    self.resources_label.setText(
                        f"You have  gold {data.gold:,}  ·  elixir {data.elixir:,}  ·  dark {data.dark:,}")
                elif kind == "storage_max":  # read in the game: shown (and saved) like a typed amount
                    village, maxes = data
                    for resource, most in maxes.items():
                        path = f"storage.{'builder_' if village == 'builder' else ''}{resource}"
                        self._set_value(path, f"{most:,}")
                    if village == "home":
                        self._fit_search_minimums(maxes)
                    self.save_timer.start()  # the day they were read too, even if the amounts didn't change
                elif kind == "village":  # the account's export, read in the game
                    name, village = data
                    if (name or None) == (self.config.profiles.active or None):
                        self._village_for, self._village = (name or None,), village
                        self._fit_search_minimums()
                        self._changed(save=False)
                        self._update_helper_pill()
                elif kind == "builder":
                    self._bb_show(data)
                    self._bb_stage("Done")
                elif kind == "attack":
                    self._show_attack(data)
                    if data.gained:
                        for key in self.gained:
                            self.gained[key] += getattr(data.gained, key)
                        self._update_stats()
                    self._show_today()
                    self._show_history()
                elif kind == "seen":
                    self._show_seen(data)
                elif kind == "screen":
                    self._show_screen(data)
                elif kind == "game":
                    self._show_game(*data)
                elif kind == "update":
                    self._show_update(*data)
                elif kind == "update_progress":
                    self._show_update_progress(*data)
                elif kind == "update_ready":
                    self._update_ready(data)
                elif kind == "update_failed":
                    self._update_failed(data)
                elif kind == "notify":
                    self.notify_result.setText(_notify_result(data))
                    tint(self.notify_result, GOOD if data and all(data.values()) else BAD)
                elif kind == "ai_models":
                    self._show_ai_models(*data)
                elif kind == "ai_answer":
                    self._show_ai_answer(*data)
                elif kind == "ai_command":
                    self._show_ai_proposal(*data)
                elif kind == "ai_suggestion":
                    self._show_ai_suggestion(data)
                elif kind == "telegram_chat":
                    self._show_telegram_chat(*data)
                elif kind == "device":
                    self._show_device(*data)
                elif kind == "moved":
                    self._moved_instance(*data)
                elif kind == "switch_list":
                    self._switch_list_seen(*data)
                elif kind == "account":  # the bot waits for the answer
                    mask, box, done, picture = data
                    try:
                        box["name"] = self._account_seen(mask, picture)
                    except Exception:
                        log.exception("Picking the account's profile failed")
                        box["name"] = None
                    finally:
                        done.set()
                elif kind == "call":  # a worker's result, handled on the window's thread
                    try:
                        data()
                    except Exception:
                        log.exception("A worker's result couldn't be shown")
                elif kind == "error":
                    self._show_problem(explain(data, self._emulator_name()))
                elif kind == "left":
                    self._left_until = data
                elif kind == "finished":
                    self._stop_when_paused = False
                    QTimer.singleShot(0, self, self.refresh_farm_pages)  # its row says it's off
                    if self.status_now.state != "problem":
                        self._show_status(self._stopped_status())
                    self.stop_button.setEnabled(False)
                    self.pause_event.clear()
                    self._show_pause_button()
                    self._changed(save=False)
                    self._show_big_buttons()
                    self._show_profiles()
                    if self._left_until is not None:
                        until, self._left_until = self._left_until, None
                        self._show_status(describe_status(f"Closed until {until:%a %H:%M}: Windows opens "
                                                          "COCFARM for the next upgrade"))
                        QTimer.singleShot(3000, self, self._close_for_wake)
        except queue.Empty:
            pass

    def _tick(self) -> None:
        from farmbot import army

        if army.ENABLED:
            self._look_for_read_army()
        if self.session_start is not None and self._running():
            seconds = int(time.monotonic() - self.session_start)
            self.stat_value["runtime"].setText(f"{seconds // 3600}h {seconds // 60 % 60:02d}m")
            self.bb_value["runtime"].setText(f"{seconds // 3600}h {seconds // 60 % 60:02d}m")

    def _show_base(self, loot, accepted: bool, screen: np.ndarray | None = None) -> None:
        self.stats["bases"] += 1
        search = self.config.search
        for key, value, minimum in (("gold", loot.gold, search.min_gold), ("elixir", loot.elixir, search.min_elixir),
                                    ("dark", loot.dark, search.min_dark)):
            self.loot_value[key].setText(f"{value:,}")
            met = value >= minimum
            floor = getattr(search, f"range_{key}", 0)
            in_band = bool(not met and getattr(search, "range_enabled", False) and 0 < floor < minimum and value >= floor)
            if in_band:
                self.loot_note[key].setText(f"{'✓' if accepted else '~'}  in {floor:,}–{minimum:,}")
                tint(self.loot_note[key], GOOD if accepted else ACCENT)
            else:
                self.loot_note[key].setText(f"{'✓' if met else '✗'}  minimum {minimum:,}")
                tint(self.loot_note[key], GOOD if met else MUTED)
        from farmbot.tasks.search import loot_value

        total = loot_value(loot, search)
        self.total_note.setText(f"Total {total:,}")
        if hasattr(self, "scout_radar") and screen is not None:
            self.scout_radar.set_frame(screen)
        self._verdict("attack" if accepted else "skip")
        if accepted and search.sound_on_match:
            QApplication.beep()
        self._update_stats()

    def _show_attack(self, record) -> None:
        t = record.target
        parts = [f"Offered {_short(t.gold)} gold · {_short(t.elixir)} elixir · {_short(t.dark)} dark"]
        if record.taken is not None:
            parts.append(f"took {record.taken:.0%}")
        self.last_attack.setText("  ·  ".join(parts))
        g = record.gained
        self.last_attack_note.setText(
            f"Gained gold {g.gold:+,} · elixir {g.elixir:+,} · dark {g.dark:+,}" if g
            else "Gain unknown: your resources couldn't be read afterwards.")

    def _show_today(self) -> None:
        """Today's attacks from the history file, so totals survive a restart."""
        from datetime import date

        from farmbot import history

        if not self.config.bot.history:
            self.stat_note["attacks"].setText("")
            for label in self.gained_today.values():
                label.setText("")
            return
        count, gained = history.totals_for(instances.resolve(self.config, self.config.bot.history), date.today())
        self.stat_note["attacks"].setText(f"Today: {count}")
        self.stat_note["attacks"].setToolTip(f"Every attack is logged to {self.config.bot.history}")
        for key, label in self.gained_today.items():
            label.setText(f"Today {_short(getattr(gained, key))}")
        self.gained_note.setText(f"Today in total: {_short(gained.gold + gained.elixir + gained.dark)}")

    def _update_stats(self) -> None:
        self.stat_value["bases"].setText(f"{self.stats['bases']:,}")
        self.stat_value["attacks"].setText(f"{self.stats['attacks']:,}")
        for key, value in self.gained.items():
            self.gained_value[key].setText(_short(value))

    def _append_log(self, level: int, line: str, links=()) -> None:
        colour = BAD if level >= logging.ERROR else WARN if level >= logging.WARNING else GOOD if "→ attack" in line else TEXT
        self.log_view.appendHtml(f'<span style="color:{colour}; font-family: Consolas, monospace;">'
                                 f'{linked_log_line(line, links)}</span>')
        if level >= logging.ERROR:
            self.error_count += 1
            self._show_error_count()

    def _clear_log(self) -> None:
        self.log_view.clear()
        self.error_count = 0
        self._show_error_count()

    def _show_error_count(self) -> None:
        """The pill after the log's title: how many errors it holds (red
        when there are any)."""
        n = self.error_count
        back = BAD if n else SUBTLE
        for label in (self.error_ticker, getattr(self, "report_errors", None)):
            if label is None:
                continue
            label.setText("No errors" if not n else f"{n:,} error{'' if n == 1 else 's'}")
            tint(label, ON_ACCENT if n else MUTED,
                 lambda: f"background: {back}; border-radius: 8px; padding: 1px 10px; font-size: 12px; "
                         "font-weight: 600;")

    def _ai_group(self, page: Page) -> None:
        """Bug report → your own AI: Ollama, on this PC, explains the errors."""
        ai = page.add(SettingCardGroup("Ask your own AI (optional)"))
        self.switch(ai, "ai.enabled", FIF.ROBOT, "Use your Ollama",
                    "A free AI on this PC (Ollama) explains errors and changes settings from a sentence.")
        self.text(ai, "ai.ollama_url", FIF.LINK, "Ollama address",
                  "Where Ollama answers: this PC unless you run it elsewhere.", width=220)
        self.ai_model = EditableComboBox()
        self.ai_model.setFixedWidth(200)
        self.ai_model.setPlaceholderText("the first it has")
        self._bind("ai.model", bind_line(self.ai_model))
        refresh = PushButton(FIF.SYNC, "List models")
        refresh.clicked.connect(self._list_ai_models)
        self._card(ai, "ai.model", FIF.TILES, "Model",
                   "Gemma, Qwen, Llama or any other you downloaded with Ollama (\"ollama pull gemma3\"). "
                   "Smaller ones answer sooner.", self.ai_model, refresh)
        self.ai_button = PrimaryPushButton(FIF.QUESTION, "Explain")
        self.ai_button.clicked.connect(self._ask_ai)
        self.ai_status = CaptionLabel("")
        self._card(ai, None, FIF.CHAT, "What went wrong?",
                   "Sends the same report as Copy the log to your Ollama, and shows its answer below.",
                   self.ai_status, self.ai_button)
        self.ai_answer = BodyLabel("")
        self.ai_answer.setWordWrap(True)
        self.ai_answer.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.ai_answer.hide()
        page.add(self.ai_answer)
        self._ai_command_cards(ai, page)
        self.number(ai, "ai.suggest_every", FIF.ROBOT, "Suggest what to do next",
                    "Every this many attacks, your Ollama suggests a next step. 0: never.", "attacks")
        self.depends("ai.enabled", "ai.ollama_url", "ai.model", "ai.suggest_every")

    def _ai_command_cards(self, group, page: Page) -> None:
        """Settings changed by a sentence (``farmbot/aicommand.py``): what
        would change is shown, and set only on Apply (saved as always)."""
        self.ai_command = LineEdit()
        self.ai_command.setPlaceholderText("e.g. only bases with 600k gold, and a break every hour")
        self.ai_command.setMinimumWidth(320)
        self.ai_command.returnPressed.connect(self._ask_ai_command)
        self.ai_command_button = PrimaryPushButton(FIF.SEND, "Ask")
        self.ai_command_button.clicked.connect(self._ask_ai_command)
        self._card(group, None, FIF.EDIT, "Change settings in words",
                   "Say what you want; your Ollama works out which settings that is. You see what would "
                   "change first, and nothing changes until you press Apply.", self.ai_command,
                   self.ai_command_button)
        self.ai_proposal = BodyLabel("")
        self.ai_proposal.setWordWrap(True)
        self.ai_proposal.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.ai_apply = PrimaryPushButton(FIF.ACCEPT, "Apply")
        self.ai_apply.clicked.connect(self._apply_ai_proposal)
        self.ai_cancel = PushButton(FIF.CLOSE, "Cancel")
        self.ai_cancel.clicked.connect(lambda: self._show_ai_proposal(None, ""))
        row = QWidget()
        buttons = QHBoxLayout(row)
        buttons.setContentsMargins(0, 0, 0, 0)
        buttons.addWidget(self.ai_apply)
        buttons.addWidget(self.ai_cancel)
        buttons.addStretch(1)
        for w in (self.ai_proposal, row):
            w.hide()
            page.add(w)
        self.ai_proposal_row = row
        self._proposal = None

    def ai_settings(self) -> list:
        """Every setting a sentence may change, as the window shows it now."""
        from farmbot import aicommand
        from farmbot.config import RESOURCES, SIDES

        values = self.collect()
        needs = self._switches_needed()
        out = []
        for path, binding in self.bindings.items():
            if not aicommand.allowed(path) or path not in values:
                continue
            field = BY_PATH[path]
            choices = getattr(binding, "choices", None)
            if field.kind == "sides":
                choices = {k: k.upper() for k in SIDES}
            elif field.kind == "resources":
                choices = {k: k for k in RESOURCES}
            if field.kind == "text" and not choices:
                continue  # (free text: names, addresses)
            card = self.cards.get(path)
            title = card_title(card) or path
            out.append(aicommand.Setting(path, title, field.kind, values[path], field.low, field.high, choices,
                                         help=aicommand.first_sentence(getattr(card, "help_text", "") or ""),
                                         needs=needs.get(id(binding), "")))
        return out

    def _switches_needed(self) -> dict[int, str]:
        """For each setting's binding (by id): the switch it does nothing
        without (its path)."""
        out: dict[int, str] = {}
        for switch, bindings, when in self.dependents:
            if when is True and switch in self.bindings and BY_PATH.get(switch, None) is not None \
                    and BY_PATH[switch].kind == "bool":
                for b in bindings:
                    out.setdefault(id(b), switch)
        return out

    def _ask_ai_command(self) -> None:
        sentence = self.ai_command.text().strip()
        if not sentence:
            return
        if not self._value("ai.enabled"):
            self._show_ai_proposal(None, "Turn on Use your Ollama first.")
            return
        from farmbot import ai, aicommand

        url, model = self._value("ai.ollama_url") or "", self._value("ai.model") or ""
        self.build_all_pages()  # (every setting on offer, with its title: pages not opened yet too)
        settings = self.ai_settings()
        self.ai_command_button.setEnabled(False)
        self.ai_proposal.setText("Asking your Ollama… (the first time takes longer)")
        tint(self.ai_proposal, MUTED)
        self.ai_proposal.show()
        self.ai_proposal_row.hide()

        def work() -> None:
            try:
                self.events.put(("ai_command", (aicommand.ask(url, model, sentence, settings), "")))
            except ai.AIError as exc:
                self.events.put(("ai_command", (None, str(exc))))
            except Exception as exc:
                self.events.put(("ai_command", (None, f"Something went wrong: {exc}")))

        self._spawn(work)

    def _show_ai_proposal(self, proposal, error: str) -> None:
        """What a sentence would change, with Apply and Cancel (or why not)."""
        self.ai_command_button.setEnabled(True)
        self._proposal = None
        self.ai_proposal_row.hide()
        if proposal is None:
            self.ai_proposal.setText(f"✗ {error}" if error else "")
            tint(self.ai_proposal, BAD)
            self.ai_proposal.setVisible(bool(error))
            return
        from farmbot import aicommand

        settings = self.ai_settings()
        titles = {s.path: s for s in settings}
        lines = []
        for path, value in proposal.changes.items():
            s = titles.get(path)
            name = aicommand.label(s, settings) if s else path
            def shown(v, s=s):
                if isinstance(v, bool):
                    return "On" if v else "Off"
                return (s.choices or {}).get(str(v), v) if s else v

            off = self._off_by(path, proposal.changes)
            lines.append(f"• {name}: {shown(s.current) if s else '?'} → {shown(value)}"
                         + (f"  (has no effect while {off} is off)" if off else ""))
        for refused in proposal.refused:
            lines.append(f"✗ Not changed: {refused}")
        note = proposal.note
        if proposal.changes:
            self._proposal = proposal
            self.ai_proposal_row.show()
            text = "Would change:\n" + "\n".join(lines)
        else:
            text = "Nothing to change." + ("\n" + "\n".join(lines) if lines else "")
        self.ai_proposal.setText(text + (f"\n{note}" if note else "")
                                 + ("\nAn AI can be wrong: check before applying." if proposal.changes else ""))
        tint(self.ai_proposal, MUTED if proposal.changes else BAD)
        self.ai_proposal.show()

    def _show_ai_suggestion(self, found) -> None:
        """A suggestion from the AI (farmbot/aiadvice.py), in a note for a minute."""
        notice(InfoBarIcon.INFORMATION, "Your AI suggests", found.text(), 60_000, self)

    def _off_by(self, path: str, changes: dict | None = None) -> str:
        """The title of the switch that makes ``path`` do nothing while it's
        off (the depends() it's under), if it is off now and ``changes``
        don't turn it on."""
        binding = self.bindings.get(path)
        changes = changes or {}
        for switch, bindings, when in self.dependents:
            if when is not True or binding not in bindings or switch not in self.bindings:
                continue
            if not changes.get(switch, self.bindings[switch].get()):
                card = self.cards.get(switch)
                return card_title(card) or switch
        return ""

    def _apply_ai_proposal(self) -> None:
        """The approved changes set in the window, checked with the rest of
        the form first (saved as any change is)."""
        from farmbot.form import validate

        proposal = self._proposal
        if proposal is None:
            return
        values = {**self.collect(), **proposal.changes}
        _, errors = validate(values)  # (the whole form: pairs like "from"/"to" checked together)
        if errors:
            path, message = next(iter(errors.items()))
            card = self.cards.get(path)
            self.ai_proposal.setText(f"✗ Not applied: {card_title(card) or path}: {message}")
            tint(self.ai_proposal, BAD)
            self.ai_proposal_row.hide()
            self._proposal = None
            return
        for path, value in proposal.changes.items():
            self.bindings[path].set(value)
        self._proposal = None
        self.ai_proposal_row.hide()
        self.ai_proposal.setText(f"✓ Applied {len(proposal.changes)} change"
                                 f"{'' if len(proposal.changes) == 1 else 's'}.")
        tint(self.ai_proposal, GOOD)

    def _list_ai_models(self) -> None:
        url = self._value("ai.ollama_url") or ""
        self.ai_status.setText("Asking Ollama…")
        tint(self.ai_status, MUTED)

        def work() -> None:
            from farmbot import ai

            try:
                self.events.put(("ai_models", (ai.models(url), "")))
            except ai.AIError as exc:
                self.events.put(("ai_models", ([], str(exc))))

        self._spawn(work)

    def _show_ai_models(self, names: list[str], error: str) -> None:
        current = self.ai_model.text()
        self.ai_model.clear()
        self.ai_model.addItems(names)
        self.ai_model.setText(current or (names[0] if names else ""))
        if error:
            self.ai_status.setText(f"✗ {error}")
        else:
            self.ai_status.setText(f"✓ {len(names)} model{'' if len(names) == 1 else 's'}" if names else
                                   "✗ No model yet: in a terminal, \"ollama pull gemma3\"")
        tint(self.ai_status, GOOD if names and not error else BAD)

    def _ask_ai(self) -> None:
        if not self._autosave():
            return
        if not self.config.ai.enabled:
            self.ai_status.setText("Turn on Explain errors with Ollama first.")
            tint(self.ai_status, BAD)
            return
        from farmbot import ai

        try:
            text, _kept = self._log_report(budget=ai.LOG_BUDGET)
        except Exception as exc:
            self._show_ai_answer("", f"Couldn't read the log: {exc}")
            return
        url, model = self.config.ai.ollama_url, self.config.ai.model
        self.ai_button.setEnabled(False)
        self.ai_status.setText("Thinking… (a minute or two on a slow PC)")
        tint(self.ai_status, MUTED)

        def work() -> None:
            try:
                self.events.put(("ai_answer", (ai.explain(url, model, text), "")))
            except ai.AIError as exc:
                self.events.put(("ai_answer", ("", str(exc))))
            except Exception as exc:
                self.events.put(("ai_answer", ("", f"Something went wrong: {exc}")))

        self._spawn(work)

    def _show_ai_answer(self, answer: str, error: str) -> None:
        self.ai_button.setEnabled(True)
        if error:
            self.ai_status.setText(f"✗ {error}")
            tint(self.ai_status, BAD)
            return
        self.ai_status.setText("✓ Its answer is below (an AI can be wrong: check before changing much)")
        tint(self.ai_status, GOOD)
        self.ai_answer.setText(answer)
        self.ai_answer.show()

    def _log_report(self, budget: int | None = None) -> tuple[str, int]:
        """The scrubbed report Copy the log makes, and the log lines kept:
        one place for what is taken out, for the clipboard and the AI alike."""
        from farmbot import logshare

        names = set(self.profiles.names())
        if self.config.profiles.active:
            names.add(self.config.profiles.active)
        files = logshare.log_files()
        # (No log file: the bot isn't writing one. The window's own log, then.)
        lines = None if files else self.log_view.toPlainText().splitlines()
        try:
            farms = max(len(instances.picked()), 1)
        except OSError:
            farms = 1
        sections = [*logshare.emulator_section(self.config.device, farms), "",
                    *logshare.settings_section(self.config)]
        extra = {} if budget is None else {"budget": budget}
        text, kept, _total = logshare.report(names, files=files, lines=lines, titles=logshare.instance_titles(),
                                             sections=sections, **extra)
        return text, kept

    def _copy_logs(self) -> None:
        """The log, personal details taken out, to the clipboard: as much as
        a GitHub issue takes, the newest lines kept."""
        try:
            text, kept = self._log_report()
        except Exception as exc:  # (a file that can't be read: say so, rather than copy nothing)
            log.warning("Couldn't copy the log: %s", exc)
            notice(InfoBarIcon.ERROR, "Couldn't copy the log", str(exc), duration=6000, parent=self)
            return
        QApplication.clipboard().setText(text)
        notice(InfoBarIcon.SUCCESS, "Copied for a bug report",
               f"Your emulator, your settings, the errors of the last days and {kept:,} log lines, with player "
               "names, instance names and other "
               "personal details taken out. Paste it into the bug report's \"COCFARM report\" box.",
               duration=6000, parent=self)

    def _theme_signal(self, *_) -> None:
        self._theme_changed()

    def closeEvent(self, event) -> None:
        hub = self.hub or self
        if not self._closing and self.separate:  # a farm in a window of its own: switch it off
            instances.pick(self.farm, False)
            self.stop_soon()
            self._flush_save()
            self.separate = False
            self.hide()
            event.ignore()
            hub.refresh_farm_pages()
            return
        if not self._closing:  # COCFARM's main window: COCFARM closes, and every farm stops
            self._closing = True
            for window in list(hub.farm_windows().values()):
                if window is not self:
                    window._closing = True
                    window.stop_now()
                    window.close()
        if self.web_server is not None:
            self.web_server.close()
            self.web_server = None
        QApplication.instance().removeEventFilter(self)
        # Let go of the app-wide hooks, so a closed window can be freed.
        logging.getLogger().removeHandler(self.log_handler)
        try:
            qconfig.themeChanged.disconnect(self._theme_signal)
        except (RuntimeError, TypeError):
            log.debug("The theme signal was already let go", exc_info=True)
        # Stop now (not a pause at the next safe point, which would wait
        # for ever on a closed window) and let the bot thread finish its
        # cleanup (releasing its farm slot and emulator) before closing.
        self.stop_now()
        if self.thread is not None:
            self.thread.join(timeout=10)
        if self.save_timer.isActive():
            self.save_timer.stop()
            self._autosave()
        super().closeEvent(event)


def _notify_result(sent: dict[str, bool]) -> str:
    """The Alerts test's outcome: which channels took the message."""
    ok = [name for name, done in sent.items() if done]
    failed = [name for name, done in sent.items() if not done]
    if not sent:
        return "✗ Nothing is set up"
    if not failed:
        return f"✓ Sent: check {', '.join(ok)}"
    return (f"✓ Sent to {', '.join(ok)} · " if ok else "") + f"✗ Not sent to {', '.join(failed)}: check its settings"


def _battle_tip(stars: int | None, damage: int | None, searches: int | None) -> str:
    """The History table's Stars cell, hovered: the damage and the bases searched."""
    if stars is None and damage is None and searches is None:
        return "Not known: not read after this attack, or it was logged by an older COCFARM"
    parts = ["Stars not read" if stars is None else f"{stars} star{'' if stars == 1 else 's'}"]
    if damage is not None:
        parts.append(f"{damage}% damage")
    if searches is not None:
        parts.append(f"{searches} base{'' if searches == 1 else 's'} searched")
    return " · ".join(parts)


def _history_kept(change: Callable[[Path], None], config_path: str | Path) -> None:
    """A change to the settings history (``snapshots``) that mustn't stop what it goes with."""
    try:
        change(snapshots.path_for(config_path))
    except OSError:
        log.warning("Settings history not updated", exc_info=True)


def _army_problem(line: str) -> str:
    """One of ``army.fit``'s lines (English: it's logged too) in the
    window's language; the units keep the game's English names."""
    import re

    def said(pattern: str) -> dict[str, str] | None:
        m = re.fullmatch(pattern, line)
        return m.groupdict() if m else None

    if line == "The bot hasn't read this account's village yet, so it can't check the army":
        return tr("The bot hasn't read this account's village yet, so it can't check the army")
    if line == "The bot hasn't seen this account's army space yet, so it can't check it":
        return tr("The bot hasn't seen this account's army space yet, so it can't check it")
    if (m := said(r"No (?P<name>.+) \((?P<kind>troop|spell|siege|hero)\)")) is not None:
        name = m["name"]
        return tr({"troop": f"No {name} (troop)", "spell": f"No {name} (spell)",
                   "siege": f"No {name} (siege machine)", "hero": f"No {name} (hero)"}[m["kind"]])
    if (m := said(r"(?P<name>.+): can't be checked here: built if the game offers it")) is not None:
        name = m["name"]
        return tr(f"{name}: can't be checked here: built if the game offers it")
    if (m := said(r"(?P<name>.+): the bot can't pick it yet \(add its picture under Advanced → Pictures\)")) is not None:
        name = m["name"]
        return tr(f"{name}: the bot can't pick it yet (add its picture under Advanced → Pictures)")
    if (m := said(r"(?P<name>.+) doesn't fit in the space")) is not None:
        name = m["name"]
        return tr(f"{name} doesn't fit in the space")
    if (m := said(r"The army needs (?P<n>\d+) troop space; this account's camps hold (?P<m>\d+)")) is not None:
        n, m = m["n"], m["m"]
        return tr(f"The army needs {n} troop space; this account's camps hold {m}")
    if (m := said(r"The spells need (?P<n>\d+) spell space; this account holds (?P<m>\d+)")) is not None:
        n, m = m["n"], m["m"]
        return tr(f"The spells need {n} spell space; this account holds {m}")
    if (m := said(r"The siege machines need (?P<n>\d+) siege space; this account holds (?P<m>\d+)")) is not None:
        n, m = m["n"], m["m"]
        return tr(f"The siege machines need {n} siege space; this account holds {m}")
    return line  # (a line this doesn't know yet: as army.py says it)


def _stamp(path: Path) -> int | None:
    """When the file was last written (None: there's none)."""
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def _short(value: int) -> str:
    sign, size = ("-" if value < 0 else ""), abs(value)
    if size >= 1_000_000:
        return f"{sign}{size / 1_000_000:.1f}M"
    if size >= 1_000:
        return f"{sign}{size / 1_000:.0f}k"
    return f"{sign}{size}"


def create_app() -> QApplication:
    app = splash.application()
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QIcon(str(LOGO)))
    setTheme(Theme.DARK)
    setThemeColor(str(ACCENT))
    return app


def run_gui(config_path: str, serial: str | None = None, start: bool = False) -> int:
    app = create_app()
    from farmbot import gui_lang
    if onboarding.new_install(config_path):  # a first start: the language Windows is in (the tour's first step)
        language = gui_lang.system_language()
    else:
        try:
            language = load_config(config_path).bot.language
        except Exception:  # (an unreadable file: the window says why, in English)
            language = i18n.ENGLISH
    gui_lang.install(app, language)
    splash.message("Building the window…")
    window = FarmbotWindow(config_path, serial)
    window.listen_for_wake()
    splash.finish(window)  # shows the window
    from farmbot import recovery

    recovery.started()  # (the next start won't ask what went wrong)
    if start:  # opened by Windows (Close COCFARM between upgrades)
        QTimer.singleShot(3000, window, window.start_on_wake)
    return app.exec()


__all__ = ["FarmbotWindow", "create_app", "run_gui"]
