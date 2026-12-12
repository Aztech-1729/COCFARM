"""The game's own "new version" window: Update pressed, the update installed
from the Play Store, the game started again.

When Supercell puts out an update, the game opens on a window asking for it
(its Update button, sometimes a Later beside it) and, once the update is
required, can't be played until it's installed. The window is told by its
words, not a picture (its look changes with the game's): a line about a
new version or an update, and a button saying just "Update". Never
"Upgrade", the village's buttons.

Update opens the game's page in the Play Store. The store isn't the game,
so its buttons are read from Android's own description of the screen
(``uiautomator``), not from pictures: "Update" pressed, then the game's
version watched until the new one is installed ("Play"/"Open" again).
A store that isn't signed in can't update: that's logged, and the game is
started again as it is.
"""

from __future__ import annotations

import logging
import re
import unicodedata
from typing import TYPE_CHECKING

from farmbot.geometry import Rect

if TYPE_CHECKING:
    from farmbot.game import Game
    from farmbot.platform.base import Device

log = logging.getLogger(__name__)

STORE = "com.android.vending"
GAME = "com.supercell.clashofclans"
BUTTON_WORDS = ("update", "update now")
# A line of the window's own text (its title or its sentence) says one of these.
WINDOW_WORDS = ("new version", "update available", "update required", "latest version", "please update",
                "needs to be updated", "update the game", "an update")
# The store's buttons in the emulator's Android language (the store follows
# Android's, not the game's): a Portuguese store shows "Atualizar" and "Jogar",
# so looking for "Update" only waited out the whole install time and never
# pressed it (Dec 2026). Each is the button's whole label, lower case; "|"
# between a language's other forms. As the store itself writes them (its own
# translations, Play Store 51.7, and Play on the game's page in each, Dec 2026).
_STORE_LABELS = (
    # language: Update, Play, Open, Sign in
    ("en", "update", "play", "open", "sign in"),
    ("pt", "atualizar", "jogar", "abrir", "fazer login|iniciar sessão"),
    ("es", "actualizar", "jugar", "abrir", "iniciar sesión|acceder"),
    ("fr", "mettre à jour", "jouer", "ouvrir", "se connecter|connexion"),
    ("de", "aktualisieren", "spielen", "öffnen", "anmelden"),
    ("it", "aggiorna", "gioca", "apri", "accedi"),
    ("nl", "updaten|bijwerken", "spelen", "openen", "inloggen"),
    ("tr", "güncelle", "oyna", "aç", "oturum aç"),
    ("ru", "обновить", "играть", "открыть", "войти"),
    ("uk", "оновити", "грати", "відкрити", "увійти"),
    ("pl", "zaktualizuj|aktualizuj", "zagraj|graj", "otwórz", "zaloguj się"),
    ("cs", "aktualizovat", "hrát", "otevřít", "přihlásit se"),
    ("hu", "frissítés", "indítás|játék", "megnyitás", "bejelentkezés|belépés"),
    ("ro", "actualizează", "joacă", "deschide", "conectează-te"),
    ("sv", "uppdatera", "spela", "öppna", "logga in"),
    ("fi", "päivitä", "toista|pelaa", "avaa", "kirjaudu sisään"),
    ("el", "ενημέρωση", "αναπαραγωγή", "άνοιγμα", "σύνδεση"),
    ("id", "update|perbarui", "mainkan|main", "buka", "login"),
    ("ms", "kemas kini|kemas kinikan", "main", "buka", "log masuk"),
    ("fil", "i-update", "i-play|maglaro|laruin", "buksan", "mag-sign in"),
    ("vi", "cập nhật", "chơi", "mở", "đăng nhập"),
    ("th", "อัปเดต", "เล่น", "เปิด", "ลงชื่อเข้าใช้"),
    ("ja", "更新|更新する", "プレイ", "開く", "ログイン"),
    ("ko", "업데이트", "플레이|플레이하기", "열기", "로그인"),
    ("zh-CN", "更新", "开始游戏|开玩", "打开", "登录"),
    ("zh-TW", "更新", "開始玩|暢玩|玩遊戲|開始遊戲", "開啟", "登入"),
    ("ar", "تحديث", "تشغيل", "فتح", "تسجيل الدخول"),
    ("fa", "به‌روزرسانی", "پخش|بازی کردن", "باز کردن", "ورود به سیستم"),  # (‌: the joiner the store writes)
    ("hi", "अपडेट करें", "खेलें", "खोलें", "साइन इन करें"),
    ("bn", "আপডেট করুন|আপডেট", "খেলুন", "খুলুন", "সাইন-ইন করুন"),
)


def _label(text: str) -> str:
    """A label as it's looked up: one way of writing each letter (Vietnamese
    "Mở" comes both as one character and as "o" with its marks), lower case."""
    return unicodedata.normalize("NFC", text).strip().lower()


STORE_WORDS = {
    meaning: tuple(dict.fromkeys(_label(word) for row in _STORE_LABELS for word in row[1 + i].split("|")))
    for i, meaning in enumerate(("update", "play", "open", "sign in"))
}
STORE_OPEN = 15.0  # s for the store to come up after Update
INSTALL_MOST = 20 * 60.0  # s the download and install may take
LOOK = 5.0  # s between looks at the store
NO_UPDATE = 30.0  # s on the store's page with no Update showing: there's none to install
FIRST_LOAD = 10 * 60.0  # s the first start after an update may load for
DUMP = "/sdcard/cocfarm_ui.xml"


def _plain(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z ]", " ", text.lower())).strip()


def find_button(lines: list[tuple[Rect, str]]) -> Rect | None:
    """The window's Update button among the OCR's ``lines``, or None when
    the screen isn't the game's update window."""
    plain = [(rect, _plain(text)) for rect, text in lines]
    if not any(any(w in text for w in WINDOW_WORDS) for _, text in plain):
        return None
    return next((rect for rect, text in plain if text in BUTTON_WORDS), None)


def version(device: Device, package: str) -> str | None:
    """The installed game's version ("19.32.4"), or None if it can't be told."""
    try:
        found = re.search(r"versionName=(\S+)", device.shell("dumpsys", "package", package))
    except Exception as exc:  # noqa: BLE001 - not known
        log.debug("Store: couldn't read the game's version: %s", exc)
        return None
    return found.group(1) if found else None


def store_buttons(device: Device) -> dict[str, tuple[int, int]]:
    """The store's words on screen (each node's text or description, lower
    case) and their middles in device pixels."""
    try:
        device.shell("rm", "-f", DUMP)
    except Exception as exc:  # noqa: BLE001 - the dump below overwrites it anyway
        log.debug("Store: couldn't remove the old screen dump: %s", exc)
    try:
        device.shell("uiautomator", "dump", DUMP)
    except Exception as exc:  # noqa: BLE001 - (MuMu's uiautomator crashes once it has written the file)
        log.debug("Store: uiautomator dump failed (the file may still be written): %s", exc)
    try:
        xml = device.shell("cat", DUMP)
    except Exception as exc:  # noqa: BLE001 - nothing read: no buttons
        log.debug("Store: couldn't read the screen dump: %s", exc)
        return {}
    found: dict[str, tuple[int, int]] = {}
    for node in re.findall(r"<node [^>]*>", xml):
        bounds = re.search(r'bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', node)
        if not bounds:
            continue
        x1, y1, x2, y2 = map(int, bounds.groups())
        for attr in ("text", "content-desc"):
            words = re.search(rf' {attr}="([^"]*)"', node)
            if words and words.group(1).strip():
                found.setdefault(_label(words.group(1)), ((x1 + x2) // 2, (y1 + y2) // 2))
    return found


def store_button(buttons: dict[str, tuple[int, int]], meaning: str) -> tuple[int, int] | None:
    """Where the store's button for ``meaning`` ("update", "play", "open",
    "sign in") is, in whichever language it shows, or None."""
    return next((buttons[word] for word in STORE_WORDS[meaning] if word in buttons), None)


def update(game: Game, button: Rect, package: str | None = None) -> bool:
    """Press the window's Update, update the game in the Play Store, start it
    again. True once a new version is installed."""
    device = game.device
    package = package or _foreground(device) or GAME
    if package == STORE:
        package = GAME
    before = version(device, package)
    log.warning("The game asks for an update (version %s installed): pressing Update", before or "?")
    game.tap(button.x + button.w // 2, button.y + button.h // 2)
    game.screen = None
    start = game.clock()
    while _foreground(device) != STORE and game.clock() - start < STORE_OPEN:
        game.wait(1)
    if _foreground(device) != STORE:  # Update didn't open it: the game's page straight
        log.info("Opening the game's Play Store page")
        _open_page(device, package)
        game.wait(3)
    pressed_at = None
    start = game.clock()
    try:
        while game.clock() - start < INSTALL_MOST:
            now = version(device, package)
            buttons = store_buttons(device)
            update_at = store_button(buttons, "update")
            if now and before and now != before and update_at is None:
                log.info("Game updated: %s -> %s", before, now)
                return True
            if store_button(buttons, "sign in"):
                log.warning("The Play Store isn't signed in, so the game can't update: sign in to Google Play "
                            "in the emulator")
                return False
            if update_at and (pressed_at is None or game.clock() - pressed_at > 60):
                log.info("Pressing Update in the Play Store")
                device.tap(*update_at)
                pressed_at = game.clock()
            elif (pressed_at is None and game.clock() - start > NO_UPDATE
                  and (store_button(buttons, "play") or store_button(buttons, "open"))):
                log.info("The Play Store has no update for the game yet (it shows Play): starting the game again")
                return False
            if _foreground(device) != STORE:
                _open_page(device, package)
            game.wait(LOOK)
        log.warning("The game's update didn't finish in %d minutes", INSTALL_MOST // 60)
        return False
    finally:
        # Closed first, then started: started straight from the store after an
        # install, it stayed on a black screen (an account's, 16 Nov 2026).
        try:
            device.stop_app(package)
        except Exception as exc:  # noqa: BLE001 - started below either way
            log.debug("Store: couldn't close the game before starting it: %s", exc)
        _close_store(device)
        game.wait(3)
        device.start_app(package)
        game.screen = None
        game.wait(5)
        _wait_loaded(game)


def _wait_loaded(game) -> None:
    """The first start after an update unpacks the new content: its loading
    screen can take minutes (an account's: over 3), and a restart in the middle
    starts it again. Waited out until anything known shows."""
    from farmbot import screens

    start = game.clock()
    while game.clock() - start < FIRST_LOAD:
        if _foreground(game.device) == STORE:
            # The store back over the game (an offer of its own: "Get a 1-month trial of Google
            # Play Pass", 10 Dec 2026): closed, nothing on it tapped, and the game brought back.
            log.info("The Play Store came back in front of the game: closing it")
            _close_store(game.device)
            game.device.start_app(GAME if (pkg := getattr(game, "package", None)) in (None, "", STORE) else pkg)
            game.screen = None
            game.wait(LOOK)
            continue
        try:
            if screens.identify(game) is not screens.Screen.UNKNOWN:
                return
        except Exception as exc:  # (the emulator slow to answer while it unpacks)
            log.debug("No look at the screen while the game loads: %s", exc)
        game.wait(LOOK)
    log.info("The game still loading %d minutes after its update; carrying on", FIRST_LOAD // 60)


def _close_store(device) -> None:
    """The Play Store closed (its offers come up over the game otherwise)."""
    try:
        device.stop_app(STORE)
    except Exception as exc:  # noqa: BLE001 - the load's own look brings the game back
        log.debug("Store: couldn't close it: %s", exc)


def _foreground(device) -> str | None:
    try:
        return device.foreground_package()
    except Exception as exc:  # noqa: BLE001 - not known
        log.debug("Store: couldn't tell the app in front: %s", exc)
        return None


def _open_page(device, package: str) -> None:
    try:
        device.shell("am", "start", "-a", "android.intent.action.VIEW", "-d", f"market://details?id={package}")
    except Exception as exc:
        log.info("Couldn't open the Play Store: %s", exc)
