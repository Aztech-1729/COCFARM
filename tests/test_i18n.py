"""The window's languages: locales/{code}.json, English when a text or a
language has no translation (farmbot/i18n.py, farmbot/gui_lang.py)."""

import json
import os
import sys
from pathlib import Path

import pytest

from farmbot import i18n

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "packaging"))

import locales as locale_tool  # noqa: E402 (packaging/locales.py)


def _folder(tmp_path, **langs):
    english = {"meta": {"code": "en", "name": "English", "native_name": "English"},
               "gui": {"page": {"theme": "Theme", "start": "Start", "town_hall": "Town Hall {level}",
                                "kept": "Kept in English", "levels": "{a} of {b} levels"}}}
    (tmp_path / "en.json").write_text(json.dumps(english), encoding="utf-8")
    for code, texts in langs.items():
        data = {"meta": {"code": code, "name": code.upper(), "native_name": code}, "gui": {"page": texts}}
        (tmp_path / f"{code}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return tmp_path


@pytest.fixture(autouse=True)
def _english_after():
    yield
    i18n.use(i18n.ENGLISH)


def test_a_text_is_shown_in_the_language_chosen(tmp_path):
    folder = _folder(tmp_path, xx={"theme": "Thème", "start": "Démarrer"})
    assert i18n.use("xx", folder) == "xx"
    assert i18n.tr("Theme") == "Thème"
    assert i18n.tr("  Start ") == "  Démarrer "  # (the spaces round it kept)


def test_what_has_no_translation_stays_english(tmp_path):
    folder = _folder(tmp_path, xx={"theme": "Thème"})
    i18n.use("xx", folder)
    assert i18n.tr("Kept in English") == "Kept in English"  # a key the language's file lacks
    assert i18n.tr("Not a window text") == "Not a window text"  # a text with no key
    assert i18n.use("zz", folder) == "en"  # a language with no file
    assert i18n.tr("Theme") == "Theme"


def test_text_made_at_run_time_keeps_its_values(tmp_path):
    folder = _folder(tmp_path, xx={"town_hall": "Hôtel de ville {level}", "levels": "{b} niveaux, dont {a}"})
    i18n.use("xx", folder)
    assert i18n.tr("Town Hall 12") == "Hôtel de ville 12"
    assert i18n.tr("3 of 7 levels") == "7 niveaux, dont 3"


def test_a_translation_with_other_placeholders_is_not_used(tmp_path):
    folder = _folder(tmp_path, xx={"town_hall": "Hôtel de ville {niveau}"})
    i18n.use("xx", folder)
    assert i18n.tr("Town Hall 12") == "Town Hall 12"


def _pair(tmp_path, english: dict, translated: dict):
    """A folder with English and one language, xx, holding these texts."""
    for code, texts in (("en", english), ("xx", translated)):
        data = {"meta": {"code": code, "name": code.upper(), "native_name": code}, "gui": {"page": texts}}
        (tmp_path / f"{code}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return tmp_path


def test_a_translation_may_leave_out_an_english_plural_ending(tmp_path):
    folder = _pair(tmp_path, {"done": "{attacks} attack{attacks2} this session", "farms": "{len} farm{len2}"},
                   {"done": "{attacks} Angriffe in dieser Sitzung", "farms": "{len} Farmen"})
    i18n.use("xx", folder)
    assert i18n.tr("3 attacks this session") == "3 Angriffe in dieser Sitzung"
    assert i18n.tr("1 attack this session") == "1 Angriffe in dieser Sitzung"
    assert i18n.tr("7 farms") == "7 Farmen"
    assert i18n.tr("Start farming") == "Start farming"  # (an ending is "s" or "es", not "ing")


def test_arabic_starting_with_an_english_word_still_reads_right_to_left(tmp_path):
    texts = {"adb": "ADB and sound", "start": "Start", "name": "{name} (instance {int})"}
    folder = _pair(tmp_path, texts, {})
    for code, own in (("ar", {"adb": "ADB والصوت", "start": "ابدأ", "name": "{name} (النسخة {int})"}),
                      ("de", {"adb": "ADB und Ton"})):
        data = {"meta": {"code": code, "name": code.upper(), "native_name": code}, "gui": {"page": own}}
        (folder / f"{code}.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert i18n.use("ar", folder) == "ar"
    assert i18n.tr("ADB and sound") == "‏ADB والصوت"  # (Qt went by the first letter: left to right)
    assert i18n.tr("MuMu (instance 1)") == "‏MuMu (النسخة 1)"
    assert i18n.tr("Start") == "ابدأ"  # (starts in Arabic: nothing needed)
    assert i18n.tr(i18n.tr("ADB and sound")) == "‏ADB والصوت"  # shown again: marked once
    assert i18n.tr("Not translated") == "Not translated"  # English stays as it is
    i18n.use("de", folder)
    assert i18n.tr("ADB and sound") == "ADB und Ton"


def test_a_second_value_of_the_same_name_is_a_value_not_a_plural_ending(tmp_path):
    # f"{amount:,} gold and {amount:,} elixir" gives {amount} and {amount2}: two amounts.
    folder = _pair(tmp_path, {"both": "Town Hall {town_hall}: {amount} gold and {amount2} elixir. "},
                   {"both": "Rathaus {town_hall}: {amount} Gold und {amount2} Elixier."})
    i18n.use("xx", folder)
    assert i18n.tr("Town Hall 15: 1,200,000 gold and 1,200,000 elixir. ") == \
        "Rathaus 15: 1,200,000 Gold und 1,200,000 Elixier. "
    assert not i18n.same_placeholders("{amount} gold and {amount2} elixir", "{amount} Gold")


def test_a_label_shown_in_capitals_is_translated_in_capitals(tmp_path):
    folder = _pair(tmp_path, {"seen": "Bases seen", "last": "Town Hall {level} next"},
                   {"seen": "Villages vus", "last": "Hôtel de ville {level} ensuite"})
    i18n.use("xx", folder)
    assert i18n.tr("BASES SEEN") == "VILLAGES VUS"
    assert i18n.tr("TOWN HALL 12 NEXT") == "HÔTEL DE VILLE 12 ENSUITE"


def test_a_value_that_is_a_text_of_its_own_is_translated_too(tmp_path):
    folder = _pair(tmp_path, {"gained": "{name} gained", "gold": "Gold"}, {"gained": "{name} gagné", "gold": "Or"})
    i18n.use("xx", folder)
    assert i18n.tr("Gold gained") == "Or gagné"
    assert i18n.tr("Rubies gained") == "Rubies gagné"  # (a value with no text of its own stays)


def test_a_translated_text_is_not_translated_again():
    english = list(i18n.flatten(i18n.read("en", ROOT / "locales")).values())
    for code, _name, _own in i18n.available(ROOT / "locales"):
        i18n.use(code, ROOT / "locales")
        for text in english:
            once = i18n.tr(text)
            assert i18n.tr(once) == once, (code, text)


def test_the_languages_list_their_own_names_english_first(tmp_path):
    folder = _folder(tmp_path, uk={"theme": "Тема"}, de={"theme": "Design"})
    assert [code for code, _name, _own in i18n.available(folder)] == ["en", "de", "uk"]


def test_a_language_s_own_name_is_plain_and_the_english_says_which_kind():
    # As "简体中文 · Chinese (Simplified)": the details in the English name only, nothing said twice.
    for code, _name, own in i18n.available():
        assert "(" not in own, f"{code}: {own}"
    assert ("pt-BR", "Portuguese", "Português") in i18n.available()


def test_the_language_windows_is_in_comes_first_then_english(tmp_path):
    folder = _folder(tmp_path, uk={"theme": "Тема"}, de={"theme": "Design"}, fr={"theme": "Thème"})
    assert [code for code, _name, _own in i18n.available(folder, first="uk")] == ["uk", "en", "de", "fr"]
    assert [code for code, _name, _own in i18n.available(folder, first="en")] == ["en", "de", "fr", "uk"]


@pytest.mark.parametrize("tags, shown", [
    (["de-DE", "en-US"], "de"),
    (["en-US", "de-DE"], "en"),  # English first in Windows: English, though German is there too
    (["pt-PT"], "pt-BR"),  # (the language's file, when its country has none)
    (["pt-BR"], "pt-BR"),
    (["zh-Hant-TW"], "zh-CN"),
    (["zh_CN"], "zh-CN"),
    (["nl-NL", "fr-BE"], "fr"),  # the first with a file
    (["nl-NL"], "en"),
    ([], "en"),
])
def test_the_language_windows_is_in_picks_the_window_s(tags, shown):
    codes = ["en", "de", "fr", "pt-BR", "zh-CN", "uk"]
    assert i18n.match(tags, codes) == shown


@pytest.mark.parametrize("tags, shown", [
    (["zh-Hant-TW"], "zh-TW"),
    (["zh-HK"], "zh-TW"),
    (["zh-Hans-CN"], "zh-CN"),
    (["zh-SG"], "zh-CN"),
    (["zh"], "zh-CN"),
    (["tl-PH"], "fil"),
    (["fil-PH"], "fil"),
])
def test_chinese_goes_by_its_script_and_tagalog_is_filipino(tags, shown):
    assert i18n.match(tags, ["en", "zh-CN", "zh-TW", "fil"]) == shown
    assert i18n.match(["zh-Hans-CN"], ["en", "zh-TW"]) == "zh-TW"  # the only Chinese there is


def test_arabic_and_persian_mirror_the_window(tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from farmbot import gui_lang

    app = QApplication.instance() or QApplication([])
    folder = _folder(tmp_path, ar={"theme": "السمة"}, de={"theme": "Design"})
    try:
        gui_lang.install(app, "ar", folder)
        assert app.layoutDirection() == Qt.LayoutDirection.RightToLeft
        gui_lang.install(app, "de", folder)
        assert app.layoutDirection() == Qt.LayoutDirection.LeftToRight
        gui_lang.install(app, "ar", folder)
        gui_lang.install(app, "en", folder)
        assert app.layoutDirection() == Qt.LayoutDirection.LeftToRight
        gui_lang.install(app, "ar", folder)
        fw = pytest.importorskip("qfluentwidgets")
        assert getattr(fw.ComboBox.paintEvent, "_mirrored", False)  # the drop-down's arrow at the free end
    finally:
        gui_lang.uninstall(app)
    assert not getattr(fw.ComboBox.paintEvent, "_mirrored", False)
    assert app.layoutDirection() == Qt.LayoutDirection.LeftToRight
    assert i18n.right_to_left("fa") and not i18n.right_to_left("fil")


def test_every_language_file_matches_english():
    assert locale_tool.check(ROOT / "locales") == []
    english = i18n.flatten(i18n.read("en", ROOT / "locales"))
    for code, _name, _own in i18n.available(ROOT / "locales"):
        data = i18n.read(code, ROOT / "locales")
        assert data["meta"]["code"] == code
        texts = i18n.flatten(data)
        for key, text in texts.items():
            for mark in ("**", "`"):  # Markdown kept as the English has it
                assert text.count(mark) == english[key].count(mark), (code, key)


def test_a_changed_english_text_is_reported_until_every_language_translates_it_again(tmp_path):
    old = {"meta": {"code": "en", "name": "English", "native_name": "English"},
           "gui": {"page": {"spends_full_storages": "Spends full storages on upgrades."}}}
    changed = locale_tool.build(old)  # (the code's text as it is now: not the same as the old one)
    key = next(k for k, t in i18n.flatten(changed).items() if t not in i18n.flatten(old).values())
    assert key != "gui.page.spends_full_storages"  # a changed text never keeps the old text's key
    (tmp_path / "en.json").write_text(json.dumps(changed), encoding="utf-8")
    fr = {"meta": {"code": "fr", "name": "French", "native_name": "Français"},
          "gui": {"page": {"spends_full_storages": "Dépense les réserves pleines."}}}
    for k, text in i18n.flatten(changed).items():  # every other text translated
        if k != key:
            node = fr
            *branches, leaf = k.split(".")
            for branch in branches:
                node = node.setdefault(branch, {})
            node[leaf] = text
    (tmp_path / "fr.json").write_text(json.dumps(fr, ensure_ascii=False), encoding="utf-8")
    problems = locale_tool.check(tmp_path, code=False)
    assert any(f"{key} needs a translation" in p for p in problems)
    assert any("spends_full_storages is no longer in en.json" in p for p in problems)
    i18n.use("fr", tmp_path)  # meanwhile the window shows the new English, never the old wording's translation
    assert i18n.tr(i18n.flatten(changed)[key]) == i18n.flatten(changed)[key]


def test_a_translation_keeping_an_english_plural_ending_is_reported(tmp_path):
    english = {"meta": {"code": "en", "name": "English", "native_name": "English"},
               "gui": {"a": "{n} attack{n2}", "b": "{amount} gold and {amount2} elixir"}}
    kept = {"meta": {"code": "xx", "name": "Xx", "native_name": "Xx"},
            "gui": {"a": "{n} hajum{n2}", "b": "{amount} zahab, {amount2} iksir"}}
    (tmp_path / "en.json").write_text(json.dumps(english), encoding="utf-8")
    (tmp_path / "xx.json").write_text(json.dumps(kept), encoding="utf-8")
    problems = locale_tool.check(tmp_path, code=False)
    assert len(problems) == 1 and "xx.json: gui.a keeps an English plural ending" in problems[0]  # not b: a second amount


def test_an_f_string_becomes_a_text_with_named_placeholders():
    import ast
    node = ast.parse('f"Town Hall {village.town_hall}: {n} of {n} done"').body[0].value
    assert locale_tool.template(node) == "Town Hall {town_hall}: {n} of {n2} done"


@pytest.mark.skipif(not os.environ.get("QT_QPA_PLATFORM") and sys.platform != "win32", reason="needs Qt")
def test_the_window_shows_the_language_and_still_works(tmp_path):
    pytest.importorskip("qfluentwidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from farmbot import gui_lang
    from farmbot.gui import FarmbotWindow, create_app

    app = create_app()
    english = i18n.read("en", ROOT / "locales")
    english["gui"]["page"] = {"theme": "Theme", "start": "Start"}
    folder = tmp_path / "locales"
    folder.mkdir()
    (folder / "en.json").write_text(json.dumps(english), encoding="utf-8")
    (folder / "xx.json").write_text(json.dumps({"meta": {"code": "xx", "name": "Test", "native_name": "Test"},
                                                "gui": {"page": {"theme": "Thème", "start": "Démarrer"}}}),
                                    encoding="utf-8")
    assert gui_lang.install(app, "xx", folder) == "xx"
    try:
        w = FarmbotWindow(str(tmp_path / "farmbot.toml"))
        try:
            w.show()
            app.processEvents()
            assert w.big_primary.text() == "Démarrer"
            w.show_page("Advanced", "app")  # (a page's text is translated as it first shows)
            app.processEvents()
            assert w.cards["bot.theme"].titleLabel.text() == "Thème"
            started = []
            w.start = lambda: started.append(1)
            w._big_primary_clicked()  # (its English word decides, not the text shown)
            assert started == [1]
        finally:
            w.close()
    finally:
        gui_lang.uninstall(app)
    assert i18n.current() == "en"


@pytest.mark.skipif(not os.environ.get("QT_QPA_PLATFORM") and sys.platform != "win32", reason="needs Qt")
def test_a_mirrored_window_keeps_the_map_and_the_slider_s_ends_where_they_are(tmp_path):
    pytest.importorskip("qfluentwidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QAbstractButton, QLabel

    from farmbot import gui_lang
    from farmbot.gui import FarmbotWindow, create_app

    app = create_app()
    (tmp_path / "locales").mkdir()
    folder = _folder(tmp_path / "locales", ar={"theme": "السمة"})  # (the rest stays English: found by its words)
    assert gui_lang.install(app, "ar", folder) == "ar"
    try:
        w = FarmbotWindow(str(tmp_path / "farmbot.toml"))
        try:
            w.resize(1280, 860)
            w.show()
            w.build_page("Home village")
            w.show_page("Home village", "attacking")
            app.processEvents()

            def x(widget):
                return widget.mapTo(w, widget.rect().center()).x()

            sides = {b.text(): b for b in w.cards["attack.sides"].findChildren(QAbstractButton)}
            assert x(sides["Top left"]) < x(sides["Top right"])  # laid out like the map, not mirrored
            assert x(sides["Bottom left"]) < x(sides["Bottom right"])
            for b in sides.values():  # its full height: Arabic's dots below the line show
                assert b.height() >= b.sizeHint().height()
            ends = {label.text(): label for label in w.cards["attack.troop_speed"].findChildren(QLabel)}
            assert x(ends["Slow"]) < x(ends["Fast"])  # the slider's slow end is its left in any language
            w.build_page("Builder base")
            w.show_page("Builder base", "attacking")
            app.processEvents()
            corner = {b.text(): b for b in w.cards["builder.corner"].findChildren(QAbstractButton)}
            assert x(corner["Left"]) < x(corner["Top"]) < x(corner["Right"])
            from qfluentwidgets import FluentIcon
            assert gui_lang.onward(FluentIcon.RIGHT_ARROW) is not FluentIcon.RIGHT_ARROW  # Next points left
        finally:
            w.close()
    finally:
        gui_lang.uninstall(app)


def test_a_text_can_be_told_in_a_language_not_in_use_and_is_kept_so(tmp_path):
    folder = _folder(tmp_path, xx={"start": "Démarrer"}, yy={"start": "Starten"})
    i18n.use("xx", folder)
    assert i18n.speak("yy", "Start", folder) == "Starten"
    assert i18n.tr("Starten") == "Starten"
    assert i18n.speak("en", "Start", folder) == "Start"  # (back to English: shown in English, as told)
    assert i18n.tr("Start") == "Start"
    i18n.use("xx", folder)  # a language put in use again: nothing kept
    assert i18n.tr("Start") == "Démarrer"
