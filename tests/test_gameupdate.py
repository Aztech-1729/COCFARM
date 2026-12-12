"""The game's update window: Update pressed, installed from the Play Store."""

import pytest

from farmbot import gameupdate, screens, wordbuttons
from farmbot.geometry import Rect
from farmbot.screens import Screen, settle

from conftest import blank_screen, draw_button

WINDOW = [(Rect(380, 300, 420, 40), "New version available!"),
          (Rect(360, 380, 460, 30), "Please update to the latest version of the game."),
          (Rect(420, 600, 110, 50), "Later"), (Rect(640, 600, 120, 50), "Update")]

# The Play Store's page as uiautomator writes it (bounds in device pixels).
STORE_UPDATE = ('<hierarchy><node text="Clash of Clans" content-desc="" bounds="[36,237][383,304]" />'
                '<node text="" content-desc="Update" bounds="[100,430][300,470]" />'
                '<node text="Update" content-desc="" bounds="[100,430][300,470]" /></hierarchy>')
STORE_PLAY = ('<hierarchy><node text="Play" content-desc="" bounds="[100,430][300,470]" />'
              '<node text="Uninstall" content-desc="" bounds="[280,430][370,470]" /></hierarchy>')
STORE_SIGN_IN = '<hierarchy><node text="Sign in" content-desc="" bounds="[300,500][500,540]" /></hierarchy>'
# The same page on an emulator whose Android is in Portuguese (as LDPlayer's
# store wrote it in December 2026: the buttons follow Android's language).
STORE_UPDATE_PT = ('<hierarchy><node text="" content-desc="Desinstalar" bounds="[36,336][216,366]" />'
                   '<node text="Desinstalar" content-desc="" bounds="[36,336][216,366]" />'
                   '<node text="" content-desc="Atualizar" bounds="[234,336][414,366]" />'
                   '<node text="Atualizar" content-desc="" bounds="[234,336][414,366]" /></hierarchy>')
STORE_PLAY_PT = ('<hierarchy><node text="" content-desc="Jogar" bounds="[97,336][155,366]" />'
                 '<node text="Jogar" content-desc="" bounds="[97,336][155,366]" />'
                 '<node text="Desinstalar" content-desc="" bounds="[269,336][380,366]" /></hierarchy>')


def test_the_update_window_is_told_by_its_words():
    assert gameupdate.find_button(WINDOW) == Rect(640, 600, 120, 50)
    # "Update" alone, or "Upgrade" under a sentence about a version, isn't the window.
    assert gameupdate.find_button([(Rect(0, 0, 50, 20), "Update")]) is None
    assert gameupdate.find_button([(Rect(0, 0, 300, 20), "New version available!"),
                                   (Rect(0, 50, 50, 20), "Upgrade")]) is None
    assert gameupdate.find_button([(Rect(0, 0, 300, 20), "Update required"),
                                   (Rect(0, 50, 80, 20), "UPDATE NOW")]) == Rect(0, 50, 80, 20)


def test_store_buttons_are_read_off_the_dump():
    class Device:
        def shell(self, *args):
            if args[0] == "uiautomator":
                raise RuntimeError("adb failed (139)")  # MuMu's: crashes after writing the file
            return STORE_UPDATE if args[0] == "cat" else ""

    buttons = gameupdate.store_buttons(Device())
    assert buttons["update"] == (200, 450) and buttons["clash of clans"] == (209, 270)


class Store:
    """The emulator: the game, then the Play Store on its page, updating
    once its Update is tapped."""

    def __init__(self, signed_in=True, has_update=True, pages=(STORE_UPDATE, STORE_PLAY), update_at=(200, 450),
                 blank_every=0):
        self.signed_in, self.has_update = signed_in, has_update
        self.front, self.version, self.taps, self.started = "com.supercell.clashofclans", "19.32.4", [], []
        self.looks, self.stopped = 0, []
        self.pages, self.update_at, self.blank_every = pages, update_at, blank_every

    def shell(self, *args):
        if args[:2] == ("dumpsys", "package"):
            return f"  versionName={self.version}\n"
        if args[0] == "am":
            self.front = gameupdate.STORE
        if args[0] == "cat":
            self.looks += 1
            if not self.signed_in:
                return STORE_SIGN_IN
            if self.has_update and self.looks >= 3 and self.update_at in self.taps:
                self.version, self.has_update = "19.40.1", False  # installed after a few looks
            if self.blank_every and self.looks % self.blank_every:
                return ""  # uiautomator's "null root node": nothing read off the store
            return self.pages[0] if self.has_update else self.pages[1]
        return ""

    def tap(self, x, y):
        self.taps.append((x, y))

    def foreground_package(self):
        return self.front

    def start_app(self, package):
        self.started.append(package)
        self.front = package

    def stop_app(self, package):
        self.stopped.append(package)


WAIT_LOADED = gameupdate._wait_loaded  # (the real one, before the stand-in below)


@pytest.fixture(autouse=True)
def _loaded_at_once(monkeypatch):
    """The game loads at once after its start (its own test below)."""
    monkeypatch.setattr(gameupdate, "_wait_loaded", lambda game: None)


class Game:
    def __init__(self, device):
        self.device, self.screen, self.now, self.taps = device, None, 0.0, []

    def tap(self, x, y):
        self.taps.append((x, y))
        self.device.front = gameupdate.STORE  # the game's Update opens the store

    def clock(self):
        return self.now

    def wait(self, seconds):
        self.now += seconds


def test_update_is_pressed_installed_and_the_game_started_again():
    device = Store()
    game = Game(device)
    assert gameupdate.update(game, Rect(640, 600, 120, 50))
    assert game.taps == [(700, 625)]  # the window's Update
    assert (200, 450) in device.taps  # the store's Update
    assert device.started == ["com.supercell.clashofclans"]
    # The store closed before the game starts: left open, it came back in front of the game with
    # an offer of its own ("Get a 1-month trial of Google Play Pass", 10 Dec 2026, MuMu).
    assert gameupdate.STORE in device.stopped


def test_a_store_not_signed_in_gives_up_and_starts_the_game():
    device = Store(signed_in=False)
    game = Game(device)
    assert not gameupdate.update(game, Rect(640, 600, 120, 50))
    assert device.taps == [] and device.started == ["com.supercell.clashofclans"]


def test_no_update_in_the_store_yet_starts_the_game_again():
    device = Store(has_update=False)
    game = Game(device)
    assert not gameupdate.update(game, Rect(640, 600, 120, 50))
    assert device.taps == [] and device.started == ["com.supercell.clashofclans"]
    assert game.now < 120  # not the whole install time


def test_the_stores_buttons_are_found_in_androids_language():
    class Device:
        def __init__(self, page):
            self.page = page

        def shell(self, *args):
            return self.page if args[0] == "cat" else ""

    pt = gameupdate.store_buttons(Device(STORE_UPDATE_PT))
    assert gameupdate.store_button(pt, "update") == (324, 351)
    assert gameupdate.store_button(pt, "play") is None and gameupdate.store_button(pt, "sign in") is None
    assert gameupdate.store_button(gameupdate.store_buttons(Device(STORE_PLAY_PT)), "play") == (126, 351)
    assert gameupdate.store_button(gameupdate.store_buttons(Device(STORE_UPDATE)), "update") == (200, 450)


def test_a_portuguese_store_is_updated_too():
    # Before: "Atualizar" wasn't known, nothing was pressed and the whole
    # install time was waited out on every account.
    device = Store(pages=(STORE_UPDATE_PT, STORE_PLAY_PT), update_at=(324, 351), blank_every=2)
    game = Game(device)
    assert gameupdate.update(game, Rect(640, 600, 120, 50))
    assert (324, 351) in device.taps  # the store's "Atualizar"
    assert game.now < 120 and device.started == ["com.supercell.clashofclans"]


def test_a_portuguese_store_with_no_update_starts_the_game_again():
    device = Store(has_update=False, pages=(STORE_UPDATE_PT, STORE_PLAY_PT))
    game = Game(device)
    assert not gameupdate.update(game, Rect(640, 600, 120, 50))
    assert device.taps == [] and game.now < 120  # "Jogar" told it: not the whole install time


def test_settle_presses_update_not_later(make_game, monkeypatch):
    state = {"window": True}

    def screens(device):
        screen = blank_screen()
        if not state["window"]:
            draw_button(screen, "buttons/battle", 200, 400)
        return screen

    pressed = []

    def update(game, button, package=None):
        pressed.append(button)
        state["window"] = False
        return True

    monkeypatch.setattr(wordbuttons, "read", lambda image: WINDOW if state["window"] else [])
    monkeypatch.setattr(gameupdate, "update", update)
    game, device = make_game(screens)
    assert settle(game) is Screen.HOME
    assert pressed == [Rect(640, 600, 120, 50)]
    assert not any(abs(x - 475) <= 60 and abs(y - 625) <= 30 for x, y in device.taps)  # never Later


def test_the_first_load_after_an_update_is_waited_out(monkeypatch):
    game = Game(Store())
    looks = []

    def identify(g):
        looks.append(g.now)
        return screens.Screen.HOME if g.now >= 240 else screens.Screen.UNKNOWN  # 4 minutes of loading

    monkeypatch.setattr(screens, "identify", identify)
    WAIT_LOADED(game)
    assert 240 <= game.now < 250 and len(looks) > 10


# The window as the game shows it over the village once loaded (8 Dec 2026, MuMu): no Later, no X.
OVER_VILLAGE = [(Rect(297, 223, 265, 24), "Update Available!"),
                (Rect(225, 294, 409, 15), "A new version OF Clash oP Clans is available. For"),
                (Rect(227, 318, 405, 18), "bhe best experience, please upd e your game."),
                (Rect(380, 403, 97, 21), "Update")]


def _village(device):
    from conftest import draw_button

    screen = blank_screen()
    draw_button(screen, "buttons/battle", 200, 400)  # (the village shows round the window: it reads as home)
    return screen


def test_the_update_window_over_a_loaded_village_is_pressed(make_game, monkeypatch):
    from farmbot.bot import Bot
    from farmbot.config import Config

    state = {"window": True}
    pressed = []

    def update(game, button, package=None):
        pressed.append((button, package))
        state["window"] = False
        return True

    monkeypatch.setattr(wordbuttons, "read", lambda image: OVER_VILLAGE if state["window"] else [])
    monkeypatch.setattr(gameupdate, "update", update)
    game, device = make_game(_village)
    device.package = "com.android.launcher"
    cfg = Config()
    Bot(game, cfg).ensure_game_running()
    assert pressed == [(Rect(380, 403, 97, 21), cfg.device.package)]


def test_no_update_window_after_the_load_presses_nothing(make_game, monkeypatch):
    from farmbot.bot import Bot
    from farmbot.config import Config

    monkeypatch.setattr(wordbuttons, "read", lambda image: [(Rect(380, 403, 97, 21), "Update")])  # (an Upgrade's? alone)
    monkeypatch.setattr(gameupdate, "update", lambda *a, **k: pytest.fail("no update window"))
    game, device = make_game(_village)
    device.package = "com.android.launcher"
    Bot(game, Config()).ensure_game_running()


def test_a_round_failed_under_the_update_window_updates_instead_of_restarting(make_game, monkeypatch):
    from farmbot.bot import Bot
    from farmbot.config import Config

    pressed = []
    monkeypatch.setattr(wordbuttons, "read", lambda image: OVER_VILLAGE)
    monkeypatch.setattr(gameupdate, "update", lambda game, button, package=None: pressed.append(button) or True)
    game, device = make_game(_village)
    bot = Bot(game, Config())
    monkeypatch.setattr(bot, "recover", lambda: pytest.fail("restarted instead of updating"))
    bot._round_failed(RuntimeError("the Battle button did nothing"))
    assert pressed == [Rect(380, 403, 97, 21)]
    assert bot.errors == 0  # (the window was the cause: not counted toward stopping)


def test_the_store_back_in_front_during_the_first_load_is_closed(monkeypatch):
    device = Store()
    device.front = gameupdate.STORE  # (its Play Pass offer, over the game)
    game = Game(device)

    def identify(g):
        if device.front != "com.supercell.clashofclans":
            return screens.Screen.UNKNOWN  # (the store's screen: nothing of the game's)
        return screens.Screen.HOME

    monkeypatch.setattr(screens, "identify", identify)
    WAIT_LOADED(game)
    assert device.stopped == [gameupdate.STORE]
    assert device.started == ["com.supercell.clashofclans"]
    assert game.now < 60  # (not the whole first-load wait)
    assert device.taps == []  # (nothing on the store's offer tapped)


class _Page:
    """A store page with these buttons, as uiautomator writes it."""

    def __init__(self, *labels):
        self.page = "<hierarchy>" + "".join(
            f'<node text="{label}" content-desc="" bounds="[{100 + 200 * i},430][{180 + 200 * i},470]" />'
            for i, label in enumerate(labels)) + "</hierarchy>"

    def shell(self, *args):
        return self.page if args[0] == "cat" else ""


# Play and Uninstall on the game's store page, Android in each language (Dec 2026)
PLAY_PAGES = {
    "pt": ("Jogar", "Desinstalar"), "es": ("Jugar", "Desinstalar"), "fr": ("Jouer", "Désinstaller"),
    "de": ("Spielen", "Deinstallieren"), "it": ("Gioca", "Disinstalla"), "nl": ("Spelen", "Verwijderen"),
    "tr": ("Oyna", "Kaldır"), "ru": ("Играть", "Удалить"), "uk": ("Грати", "Видалити"),
    "pl": ("Zagraj", "Odinstaluj"), "cs": ("Hrát", "Odinstalovat"), "hu": ("Indítás", "Eltávolítás"),
    "ro": ("Joacă", "Dezinstalează"), "sv": ("Spela", "Avinstallera"), "fi": ("Toista", "Poista"),
    "el": ("Αναπαραγωγή", "Απεγκατάσταση"), "id": ("Mainkan", "Uninstal"), "ms": ("Main", "Nyahpasang"),
    "vi": ("Chơi", "Gỡ cài đặt"), "th": ("เล่น", "ถอนการติดตั้ง"), "ja": ("プレイ", "アンインストール"),
    "ko": ("플레이", "제거"), "zh-CN": ("开始游戏", "卸载"), "zh-TW": ("開始玩", "解除安裝"),
    "ar": ("تشغيل", "إلغاء التثبيت"), "fa": ("پخش", "حذف نصب"), "hi": ("खेलें", "अनइंस्टॉल करें"),
    "bn": ("খেলুন", "আনইনস্টল করুন"),
}


def test_play_is_found_on_the_game_page_in_every_language():
    for language, labels in PLAY_PAGES.items():
        buttons = gameupdate.store_buttons(_Page(*labels))
        assert gameupdate.store_button(buttons, "play") == (140, 450), language
        assert gameupdate.store_button(buttons, "update") is None, language


def test_every_language_has_all_four_buttons():
    for row in gameupdate._STORE_LABELS:
        assert len(row) == 5 and all(row[1:]), row[0]
    for words in gameupdate.STORE_WORDS.values():
        assert all(word == word.lower().strip() for word in words)


def test_a_label_is_found_however_its_letters_are_written():
    import unicodedata
    # Vietnamese "Cập nhật" as the store wrote it once: plain letters and their marks apart
    apart = unicodedata.normalize("NFD", "Cập nhật")
    assert apart != "Cập nhật"
    assert gameupdate.store_button(gameupdate.store_buttons(_Page(apart, "Gỡ cài đặt")), "update") == (140, 450)
    # Persian's Update, with the joiner the store writes between its two words
    assert gameupdate.store_button(gameupdate.store_buttons(_Page("به‌روزرسانی")), "update") == (140, 450)
    assert gameupdate.store_button(gameupdate.store_buttons(_Page("Updaten")), "update") == (140, 450)  # (Dutch)
