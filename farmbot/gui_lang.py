"""Shows the window in the language chosen (Advanced -> Appearance ->
Language): the text the window's code writes in English goes through
:func:`farmbot.i18n.tr` on its way to the screen.

Two ways in, so the window's code stays as it is: Qt's and qfluentwidgets'
text setters (``setText``, ``setToolTip``, ``addItem``...) are wrapped,
and every widget's text is looked at as it shows (text given to a
constructor never passes a setter). Nothing is wrapped in English.

The window never reads its own text back to decide what to do (a button's
English word is kept in its "english" property): what's shown may be
translated.
"""

from __future__ import annotations

import functools
import logging

from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtWidgets import (QAbstractButton, QApplication, QComboBox, QLabel, QLineEdit, QPlainTextEdit,
                               QTableWidget, QTextEdit, QWidget)

from farmbot import i18n
from farmbot.i18n import tr

log = logging.getLogger(__name__)

_installed: list[tuple[type, str, object]] = []  # (class, method, the original) to put back


def _wrap(cls: type, name: str, *at: int | str) -> None:
    """``cls.name`` translates its arguments at the positions (after self)
    or keywords ``at`` before going on."""
    original = cls.__dict__.get(name)
    if original is None or getattr(original, "_translates", False):
        return

    @functools.wraps(original)
    def translating(self, *args, **kwargs):
        if name != "setPlaceholderText" and _skip(self):  # (a hint isn't the player's text)
            return original(self, *args, **kwargs)
        args = list(args)
        for spot in at:
            if isinstance(spot, int) and spot < len(args) and isinstance(args[spot], str):
                args[spot] = tr(args[spot])
            elif isinstance(spot, int) and spot < len(args) and isinstance(args[spot], (list, tuple)):
                args[spot] = [tr(t) if isinstance(t, str) else t for t in args[spot]]
            elif isinstance(spot, str) and isinstance(kwargs.get(spot), str):
                kwargs[spot] = tr(kwargs[spot])
        return original(self, *args, **kwargs)

    translating._translates = True
    setattr(cls, name, translating)
    _installed.append((cls, name, original))


def _skip(widget) -> bool:
    """A box the player types into: its items are theirs (names, models)."""
    try:
        from qfluentwidgets import EditableComboBox
    except ImportError:  # pragma: no cover
        return False
    return isinstance(widget, EditableComboBox) or (isinstance(widget, QComboBox) and widget.isEditable())


def _qt_setters() -> None:
    _wrap(QLabel, "setText", 0)
    _wrap(QAbstractButton, "setText", 0)
    _wrap(QWidget, "setToolTip", 0)
    _wrap(QWidget, "setWindowTitle", 0)
    _wrap(QLineEdit, "setPlaceholderText", 0)
    _wrap(QTextEdit, "setPlaceholderText", 0)
    _wrap(QPlainTextEdit, "setPlaceholderText", 0)
    _wrap(QComboBox, "addItem", 0)  # (text, data): the text only
    _wrap(QComboBox, "addItems", 0)
    _wrap(QComboBox, "setItemText", 1)
    _wrap(QTableWidget, "setHorizontalHeaderLabels", 0)
    try:
        from PySide6.QtCharts import QAbstractAxis, QAbstractSeries, QChart
    except ImportError:  # pragma: no cover
        return
    _wrap(QChart, "setTitle", 0)
    _wrap(QAbstractAxis, "setTitleText", 0)
    _wrap(QAbstractSeries, "setName", 0)


def _fluent_setters() -> None:
    import qfluentwidgets as fw
    from qfluentwidgets.components.widgets.combo_box import ComboBoxBase
    for cls in (fw.CommandButton, fw.NavigationPushButton, fw.NavigationTreeWidget, fw.NavigationItemHeader,
                fw.SplitPushButton, fw.SwitchButton, fw.BreadcrumbItem, fw.ToolTip):
        _wrap(cls, "setText", 0)
    for cls in (fw.SettingCard, fw.CardGroupWidget):
        _wrap(cls, "setTitle", 0)
        _wrap(cls, "setContent", 0)
    _wrap(fw.HeaderCardWidget, "setTitle", 0)
    _wrap(fw.NavigationAvatarWidget, "setName", 0)
    _wrap(fw.SwitchButton, "setOnText", 0)
    _wrap(fw.SwitchButton, "setOffText", 0)
    _wrap(fw.Pivot, "addItem", 1, "text")
    _wrap(fw.Pivot, "insertItem", 2, "text")
    _wrap(fw.Pivot, "setItemText", 1)
    _wrap(fw.NavigationInterface, "addItem", 2, "text", "tooltip")
    _wrap(fw.NavigationInterface, "insertItem", 3, "text")
    _wrap(fw.FluentWindow, "addSubInterface", 2, "text")
    _wrap(ComboBoxBase, "addItem", 0, "text")
    _wrap(ComboBoxBase, "addItems", 0)
    _wrap(ComboBoxBase, "setItemText", 1)
    for cls in (fw.ComboBox, fw.EditableComboBox):
        _wrap(cls, "setPlaceholderText", 0)


def _combo_arrow() -> None:
    """Fluent's drop-down paints its arrow at the right end in any
    direction; mirrored, its text sits at the right and the room for the
    arrow at the left, so the arrow went over the text's end. It goes to the
    left there."""
    import qfluentwidgets as fw
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QPainter
    from PySide6.QtWidgets import QPushButton
    original = fw.ComboBox.__dict__.get("paintEvent")
    if original is None or getattr(original, "_mirrored", False):
        return

    @functools.wraps(original)
    def painting(self, event):
        if not self.isRightToLeft():
            return original(self, event)
        QPushButton.paintEvent(self, event)  # (as Fluent's own, the arrow at the other end)
        painter = QPainter(self)
        painter.setRenderHints(QPainter.Antialiasing)
        if self.isHover:
            painter.setOpacity(0.8)
        elif self.isPressed:
            painter.setOpacity(0.7)
        rect = QRectF(12, self.height() / 2 - 5 + self.arrowAni.y, 10, 10)
        if fw.isDarkTheme():
            fw.FluentIcon.ARROW_DOWN.render(painter, rect)
        else:
            fw.FluentIcon.ARROW_DOWN.render(painter, rect, fill="#646464")

    painting._mirrored = True
    fw.ComboBox.paintEvent = painting
    _installed.append((fw.ComboBox, "paintEvent", original))


def translate(widget: QWidget) -> None:
    """``widget``'s own text, as it is now, in the language in use."""
    tip = widget.toolTip()
    if tip:
        widget.setToolTip(tip)  # (the wrapped setters translate)
    if isinstance(widget, (QLabel, QAbstractButton)):
        if widget.text():
            widget.setText(widget.text())
    elif isinstance(widget, (QLineEdit, QTextEdit, QPlainTextEdit)):
        if widget.placeholderText():
            widget.setPlaceholderText(widget.placeholderText())
    elif isinstance(widget, QComboBox) and not _skip(widget):
        for i in range(widget.count()):
            widget.setItemText(i, widget.itemText(i))
    else:
        _translate_fluent(widget)
    if widget.isWindow() and widget.windowTitle():
        widget.setWindowTitle(widget.windowTitle())


def _translate_fluent(widget: QWidget) -> None:
    """qfluentwidgets' widgets that keep their text themselves."""
    import qfluentwidgets as fw
    from qfluentwidgets.components.widgets.combo_box import ComboBoxBase
    if isinstance(widget, ComboBoxBase) and not _skip(widget):
        for i, item in enumerate(list(getattr(widget, "items", []))):
            if item.text:
                widget.setItemText(i, item.text)
    elif isinstance(widget, fw.NavigationAvatarWidget):
        if getattr(widget, "name", ""):
            widget.setName(widget.name)
    elif isinstance(widget, (fw.NavigationPushButton, fw.NavigationItemHeader)):
        text = widget.text() if callable(getattr(widget, "text", None)) else ""
        if text:
            widget.setText(text)


def onward(icon):
    """A Fluent icon that points along a line (Next's arrow, Back's, a
    folded row's chevron), mirrored when the window is (Arabic, Persian):
    Next points the way the window reads."""
    if QApplication.layoutDirection() != Qt.LayoutDirection.RightToLeft:
        return icon
    from PySide6.QtCore import QRectF
    from PySide6.QtGui import QIcon, QTransform
    from qfluentwidgets import FluentIconBase, Theme

    class Mirrored(FluentIconBase):
        def path(self, theme=Theme.AUTO) -> str:
            return icon.path(theme)

        def render(self, painter, rect, theme=Theme.AUTO, indexes=None, **attributes):  # (how buttons draw it)
            r = QRectF(rect)
            painter.save()
            painter.translate(2 * r.x() + r.width(), 0)
            painter.scale(-1, 1)
            icon.render(painter, rect, theme, indexes, **attributes)
            painter.restore()

        def icon(self, theme=Theme.AUTO, color=None) -> QIcon:
            return QIcon(icon.icon(theme, color).pixmap(64, 64).transformed(QTransform().scale(-1, 1)))

    return Mirrored()


def mirror(label: QLabel) -> None:
    """In a right-to-left window (Arabic, Persian) ``label`` starts at the
    right whatever its text: Qt lines a label up by its text's own
    direction, so a number, a dash or an English word went to the left
    under an Arabic heading on the right. One set to the right goes to the
    left; a centred one stays. (Its text is left as it is: the window reads
    some back.)"""
    align = label.alignment()
    if align & Qt.AlignmentFlag.AlignAbsolute:
        return  # (lined up already, or meant to be on that side whatever the direction)
    side = align & Qt.AlignmentFlag.AlignHorizontal_Mask
    if side == Qt.AlignmentFlag.AlignLeft:
        side = Qt.AlignmentFlag.AlignRight
    elif side == Qt.AlignmentFlag.AlignRight:
        side = Qt.AlignmentFlag.AlignLeft
    else:
        return
    label.setAlignment((align & Qt.AlignmentFlag.AlignVertical_Mask) | side | Qt.AlignmentFlag.AlignAbsolute)


class _OnShow(QObject):
    """Translates each widget as it shows (and, right to left, lines its labels up)."""

    def eventFilter(self, obj, event):
        if event.type() == QEvent.Show and isinstance(obj, QWidget):
            try:
                translate(obj)
                if isinstance(obj, QLabel) and QApplication.layoutDirection() == Qt.LayoutDirection.RightToLeft:
                    mirror(obj)
            except Exception:  # never stop the window over its text
                log.debug("Couldn't translate a %s", type(obj).__name__, exc_info=True)
        return False


_filter: _OnShow | None = None


def system_language(folder=None) -> str:
    """The language Windows shows itself in, if COCFARM has it (English if
    not): its display languages in the order the player put them."""
    from PySide6.QtCore import QLocale

    try:
        tags = QLocale.system().uiLanguages()
    except Exception:  # never stop the window over it
        log.debug("Couldn't read Windows' languages", exc_info=True)
        tags = []
    found = i18n.match(tags, [code for code, _name, _own in i18n.available(folder)])
    log.info("Windows' languages: %s -> %s", ", ".join(tags) or "none", found)
    return found


def install(app: QApplication, code: str, folder=None) -> str:
    """Show the window in ``code``'s language from now on (English when it
    has no file, or ``code`` is English). Returns the language in use."""
    global _filter
    used = i18n.use(code or i18n.ENGLISH, folder)
    # Arabic and Persian read right to left: the whole window is mirrored.
    app.setLayoutDirection(Qt.LayoutDirection.RightToLeft if i18n.right_to_left(used)
                           else Qt.LayoutDirection.LeftToRight)
    if used == i18n.ENGLISH:
        uninstall(app)
        return used
    _qt_setters()
    _fluent_setters()
    _combo_arrow()
    if _filter is None:
        _filter = _OnShow(app)
        app.installEventFilter(_filter)
    log.info("Window language: %s", used)
    return used


def uninstall(app: QApplication | None = None) -> None:
    """Back to English: the setters as Qt made them, no filter."""
    global _filter
    while _installed:
        cls, name, original = _installed.pop()
        setattr(cls, name, original)
    if _filter is not None:
        (app or QApplication.instance()).removeEventFilter(_filter)
        _filter = None
    instance = app or QApplication.instance()
    if instance is not None:
        instance.setLayoutDirection(Qt.LayoutDirection.LeftToRight)
    i18n.use(i18n.ENGLISH)
