"""The window's languages: ``locales/{code}.json``, one nested file per
language, each with a ``meta`` block (``code``, ``name``, ``native_name``)
and the same keys as ``locales/en.json``.

The window's text is written in English in the code; :func:`tr` turns an
English text into the chosen language's. It finds the English text's key
in ``en.json`` and takes that key's text from the chosen language's file.
Text made while the window runs ("Town Hall 7") is matched against the
English texts with placeholders (``"Town Hall {level}"``), and the
placeholders' values carried over into the translation. Anything not
found (a key missing from the language's file, a text with no key, a
language with no file) stays in English.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

LOCALES = Path(__file__).resolve().parent.parent / "locales"
ENGLISH = "en"
PLACEHOLDER = re.compile(r"\{([A-Za-z_][A-Za-z0-9_]*)\}")
RIGHT_TO_LEFT = {"ar", "fa", "he", "ur"}  # languages written right to left: the window is mirrored for them
RLM = "\u200f"  # the right-to-left mark (invisible): what follows starts a right-to-left text
LATIN_START = re.compile(r"\s*[A-Za-z]")  # a text starting with an English word or name
TEMPLATE_LETTERS = 4  # a text with placeholders needs this many letters besides them to be matched by its shape


def flatten(tree: dict, prefix: str = "") -> dict[str, str]:
    """``{"a": {"b": "text"}}`` -> ``{"a.b": "text"}`` (``meta`` left out)."""
    out: dict[str, str] = {}
    for key, value in tree.items():
        if not prefix and key == "meta":
            continue
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            out.update(flatten(value, path))
        elif isinstance(value, str):
            out[path] = value
    return out


def read(code: str, folder: Path | None = None) -> dict:
    """A language's file as it is ({} if it's missing or unreadable)."""
    path = (folder or LOCALES) / f"{code}.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError):
        log.warning("Couldn't read the %s language file", code, exc_info=True)
        return {}


def available(folder: Path | None = None, first: str = "") -> list[tuple[str, str, str]]:
    """Every language with a file: (code, English name, own name), ``first``
    first (the language Windows is in), then English, then by English name."""
    found = []
    for path in sorted((folder or LOCALES).glob("*.json")):
        meta = read(path.stem, folder).get("meta", {})
        found.append((meta.get("code", path.stem), meta.get("name", path.stem), meta.get("native_name", path.stem)))
    return sorted(found, key=lambda lang: (lang[0] != first, lang[0] != ENGLISH, lang[1]))


def match(tags, codes) -> str:
    """The language to show for Windows' display languages ``tags``, most
    wanted first ("de-DE", "pt-PT", "zh-Hant-TW"), among the ``codes`` with a
    file. The first tag with a file of its own wins, English included (a
    German speaker whose Windows is in English first gets English): its
    exact code, else its language's (pt-PT -> pt-BR). Chinese goes by its
    script: Traditional (zh-Hant, zh-TW, zh-HK, zh-MO) -> zh-TW, else zh-CN,
    and either takes the other when only the other has a file. Tagalog
    (tl) is Filipino (fil). English when none has one."""
    by_code = {c.lower(): c for c in codes}
    by_language: dict[str, str] = {}
    for code in codes:
        by_language.setdefault(code.split("-")[0].lower(), code)
    for tag in tags:
        tag = str(tag).replace("_", "-").strip()
        if not tag:
            continue
        exact = by_code.get(_meant(tag))
        found = exact or by_language.get(tag.split("-")[0].lower())
        if found:
            return found
    return ENGLISH


def _meant(tag: str) -> str:
    """The code a Windows language tag means, in lower case: Chinese by its
    script ("zh-Hant-TW" -> "zh-tw"), Tagalog as Filipino."""
    parts = tag.lower().split("-")
    if parts[0] == "zh":
        return "zh-tw" if any(p in ("hant", "tw", "hk", "mo") for p in parts[1:]) else "zh-cn"
    if parts[0] == "tl":
        return "fil"
    return tag.lower()


def right_to_left(code: str) -> bool:
    """``code``'s language is written right to left (Arabic, Persian)."""
    return code.split("-", maxsplit=1)[0].lower() in RIGHT_TO_LEFT


def english_endings(english: str) -> set[str]:
    """The placeholders that only make an English plural: ``{attacks2}``
    right after a word ("attack{attacks2}" -> "attack" or "attacks"). A
    second value of the same name elsewhere ("{amount} gold and {amount2}
    elixir") is a value of its own."""
    names = PLACEHOLDER.findall(english)
    return {m.group(1) for m in re.finditer(r"[^\W\d_]\{([A-Za-z_]\w*2)\}", english) if m.group(1)[:-1] in names}


def same_placeholders(english: str, translated: str) -> bool:
    """``translated`` has ``english``'s placeholders: all of them, and no
    others, except that it may leave out an English plural's ending
    (``{attacks2}`` beside ``{attacks}``: "attack{attacks2}" -> "attack" or
    "attacks"), which only English needs."""
    want, have = set(PLACEHOLDER.findall(english)), set(PLACEHOLDER.findall(translated))
    return have <= want and want - have <= english_endings(english)


def _shape(english: str) -> tuple[re.Pattern, list[str]] | None:
    """A text with placeholders as a pattern matching what it becomes."""
    names = PLACEHOLDER.findall(english)
    if not names or len(re.findall(r"[^\W\d_]", PLACEHOLDER.sub("", english))) < TEMPLATE_LETTERS:
        return None
    endings = english_endings(english)
    parts, at, seen = [], 0, set()
    for m in PLACEHOLDER.finditer(english):
        parts.append(re.escape(english[at:m.start()]))
        name = m.group(1)
        # An English plural's ending ("attack{attacks2}") is "s" or nothing, never more of a word
        # ("{len} farm{len2}" mustn't take "Start farming").
        value = r"(?:s|es)?" if name in endings else ".+?"
        parts.append(f"(?P={name})" if name in seen else f"(?P<{name}>{value})")
        seen.add(name)
        at = m.end()
    parts.append(re.escape(english[at:]))
    return re.compile("".join(parts), re.DOTALL), names


class Catalog:
    """One language's texts, keyed by their English text."""

    def __init__(self, code: str = ENGLISH, folder: Path | None = None):
        self.code = code
        self.rtl = right_to_left(code)
        english = flatten(read(ENGLISH, folder))
        own = flatten(read(code, folder)) if code != ENGLISH else {}
        self.texts: dict[str, str] = {}
        shapes = []
        for key, text in english.items():
            done = own.get(key)
            if not done or done == text or text in self.texts:
                continue
            if not same_placeholders(text, done):
                log.debug("The %s text of %s has other placeholders than the English: left in English", code, key)
                continue
            # The English's spaces round it, whatever the translation kept (" and " joins words).
            done = text[:len(text) - len(text.lstrip())] + done.strip() + text[len(text.rstrip()):]
            self.texts[text] = done
            shape = _shape(text)
            if shape is not None:
                shapes.append((len(PLACEHOLDER.sub("", text)), shape[0], done))
        # What's already translated (the window shows it, and hands it back when a widget shows again).
        self.done = set(self.texts.values())
        self.upper = {text.upper(): done.upper() for text, done in self.texts.items()}
        # The longest first: "Town Hall {level} plans" before "Town Hall {level}".
        self.shapes = [(pattern, re.compile(pattern.pattern, re.IGNORECASE | re.DOTALL), done)
                       for _, pattern, done in sorted(shapes, key=lambda s: -s[0])]

    def tr(self, text: str) -> str:
        done = self._tr(text)
        if self.rtl and done != text and LATIN_START.match(done):
            # Arabic or Persian that starts with an English word ("COCFARM نفسه: ...", "ADB والصوت"):
            # Qt takes a text's direction from its first letter, which ran the sentence left to right.
            return RLM + done
        return done

    def _tr(self, text: str) -> str:
        if not self.texts or not text:
            return text
        done = self.texts.get(text)
        if done is not None:
            return done
        if text in self.done:
            return text
        inner = text.strip()
        if inner != text and inner in self.texts:
            return text.replace(inner, self.texts[inner], 1)
        if inner.isupper():  # a label shown in capitals ("BASES SEEN"): its text upper-cased
            done = self.upper.get(inner)
            if done is not None:
                return text.replace(inner, done, 1)
        capitals = inner.isupper()
        for pattern, any_case, done in self.shapes:
            m = pattern.fullmatch(text) or (any_case.fullmatch(text) if capitals else None)
            if m:
                # What went in may be a text of its own ("Gold" in "{name} gained").
                values = {k: self._tr(v) for k, v in m.groupdict().items()}
                out = PLACEHOLDER.sub(lambda p: values.get(p.group(1), p.group(0)), done)
                return out.upper() if capitals else out
        return text


_catalog = Catalog(ENGLISH)
_as_is: set[str] = set()  # text already in another language: shown as written


def use(code: str, folder: Path | None = None) -> str:
    """Show the window in ``code``'s language from now on (English when it
    has no file). Returns the code in use."""
    global _catalog
    have = {c for c, _name, _own in available(folder)}
    _catalog = Catalog(code if code in have else ENGLISH, folder)
    _as_is.clear()
    return _catalog.code


def speak(code: str, text: str, folder: Path | None = None) -> str:
    """``text`` (English) in ``code``'s language, not the one in use (to tell
    something in the language just picked), and kept so: the window shows it
    as written."""
    have = {c for c, _name, _own in available(folder)}
    done = Catalog(code, folder).tr(text) if code in have and code != ENGLISH else text
    _as_is.add(done)
    return done


def current() -> str:
    return _catalog.code


def tr(text: str) -> str:
    """``text`` (English) in the language in use."""
    return text if text in _as_is else _catalog.tr(text)
