"""Builds locales/en.json from the window's English text, and checks every
language's file against it.

    python packaging/locales.py          # (re)write locales/en.json from the code
    python packaging/locales.py --check  # en.json up to date, and every language's file: its meta,
                                         # a translation of every text (none of an older wording), its placeholders

The window's text stays written in the code; en.json gathers it under keys
(by where it sits: ``gui.<class or function>.<first words>``), and each
language's file gives the same keys in its language (farmbot/i18n.py).
Text made at run time (an f-string) is kept with placeholders named after
what goes in them: ``f"Town Hall {village.town_hall}"`` -> ``"Town Hall {town_hall}"``.
A text that keeps its key keeps it when en.json is rebuilt, so translations
of unchanged text stay.
"""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from farmbot import i18n  # noqa: E402

SOURCES = {"gui": ROOT / "farmbot" / "gui.py", "tour": ROOT / "farmbot" / "tour.py",
           "form": ROOT / "farmbot" / "form.py", "friendly": ROOT / "farmbot" / "friendly.py"}
# Words qfluentwidgets shows itself (its switches, its dialogs' buttons).
WIDGETS = {"On": "on", "Off": "off", "OK": "ok", "Cancel": "cancel", "Yes": "yes", "No": "no", "Close": "close"}
LOGGING = {"debug", "info", "warning", "error", "exception", "critical"}
NOT_TEXT = re.compile(r"""^[a-z0-9_.\-/:\\]*$  # a key, a path
                       | ^[\w\-]*[_./\\:][\w.\-/:\\]*$  # a dotted or snake name: bot.theme, MAX_SIZE
                       | ^https?://  # a link
                       | [;{]\s*$ | ^\s*[\w-]+\s*:\s*[^;]+;  # a style sheet
                       | ^%  # a format
                       | \||\.\*|\[\^|\(\?|\\[dsw]  # a pattern: "is using port|still holds port"
                       | ^\S+\ $  # a word that starts a sentence, looked for ("The ")
                       """, re.VERBOSE)
WORD = re.compile(r"[^\W\d_]{2,}")


def _name(node: ast.AST) -> str:
    """What goes in a placeholder, by name: the last name in its expression."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    if isinstance(node, ast.Call):
        return _name(node.func)
    if isinstance(node, ast.Subscript):
        inner = node.slice
        if isinstance(inner, ast.Constant) and isinstance(inner.value, str) and inner.value.isidentifier():
            return inner.value
        return _name(node.value)
    for child in ast.iter_child_nodes(node):
        found = _name(child)
        if found != "value":
            return found
    return "value"


def template(node: ast.JoinedStr) -> str | None:
    """An f-string as text with named placeholders (None with literal braces)."""
    out, used = [], {}
    for part in node.values:
        if isinstance(part, ast.Constant):
            if "{" in part.value or "}" in part.value:
                return None
            out.append(part.value)
        else:
            name = re.sub(r"\W", "", _name(part.value).lstrip("_")) or "value"
            used[name] = used.get(name, 0) + 1
            out.append("{%s}" % (name if used[name] == 1 else f"{name}{used[name]}"))
    return "".join(out)


def is_text(s: str) -> bool:
    # (a placeholder's name is no word shown, nor a tag's: '<span style=...>{line}</span>' is markup only)
    words = re.sub(r"<[^<>]*>", "", i18n.PLACEHOLDER.sub("", s)).strip()
    if not words or not WORD.search(words) or NOT_TEXT.search(s) or "\\" in s:
        return False
    if " " not in s.strip() and (words.isupper() or re.fullmatch(r"[A-Z][a-z]+[A-Z]\w*", words)):
        return False  # an icon's name (MOVE), a class's (SettingCardGroup), a short code (DPI)
    return " " in s.strip() or words[0].isupper() or not words.isascii()


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name).lower().strip("_") or "module"


def texts(path: Path) -> list[tuple[str, str]]:
    """(scope, English text) for each text in ``path``'s code, in order."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    parents: dict[ast.AST, ast.AST] = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(body[0].value)
    found = []

    def scope_of(node: ast.AST) -> str:
        names = []
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                names.append(node.name)
        return _snake(names[-1]) if names else "module"

    def logged(node: ast.AST) -> bool:
        while node in parents:
            node = parents[node]
            if isinstance(node, ast.Call):
                f = node.func
                if isinstance(f, ast.Attribute) and f.attr in LOGGING and isinstance(f.value, ast.Name) and \
                        f.value.id in ("log", "logging", "logger"):
                    return True
                if isinstance(f, ast.Name) and f.id in ("ValueError", "RuntimeError", "KeyError", "TypeError"):
                    return True
            if isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.stmt)):
                return False
        return False

    for node in ast.walk(tree):
        if node in docstrings or isinstance(parents.get(node), ast.JoinedStr):
            continue
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if "{" in text or "}" in text:
                continue
        elif isinstance(node, ast.JoinedStr):
            text = template(node)
            if text is None:
                continue
        else:
            continue
        parent = parents.get(node)
        asked = isinstance(parent, ast.Call) and isinstance(parent.func, ast.Name) and parent.func.id == "tr"
        if isinstance(parent, ast.Subscript) and parent.slice is node:
            continue  # a dict's key read: d["Gold"]
        if not asked and (not is_text(text) or logged(node)):
            continue  # (what's passed to tr() is always text)
        if not text.strip() or not WORD.search(text):
            continue
        found.append((scope_of(node), text))
    return found


def _slug(text: str) -> str:
    words = re.findall(r"[a-z0-9]+", i18n.PLACEHOLDER.sub(r"\1", text).lower())
    return "_".join(words[:5]) or "text"


def build(old: dict | None = None) -> dict:
    """en.json's content from the code, reusing the keys of ``old``."""
    old_keys = {}
    for key, text in i18n.flatten(old or {}).items():
        old_keys.setdefault(text, key)
    # A key once another text's is never given to a new one: the languages'
    # files still hold that text's translation under it.
    retired = set(i18n.flatten(old or {}))
    tree: dict = {"meta": {"code": "en", "name": "English", "native_name": "English"},
                  "widgets": {key: text for text, key in WIDGETS.items()}}
    taken = set(i18n.flatten(tree))
    have = {text for text in WIDGETS}
    for area, path in SOURCES.items():
        for scope, text in texts(path):
            if text in have:
                continue
            have.add(text)
            key = old_keys.get(text)
            if key is None or key in taken or not key.startswith(f"{area}."):
                base = f"{area}.{scope}.{_slug(text)}"
                key, n = base, 2
                while key in taken or key in retired:
                    key, n = f"{base}_{n}", n + 1
            taken.add(key)
            node = tree
            *branches, leaf = key.split(".")
            for branch in branches:
                node = node.setdefault(branch, {})
            node[leaf] = text
    return tree


def english_endings(english: str) -> list[str]:
    return sorted(i18n.english_endings(english))


def check(folder: Path = ROOT / "locales", code: bool = True) -> list[str]:
    """What's wrong with the language files (nothing: []).

    Any change to the window's English (a word added, a sentence cut) makes
    a new key for that text, so it can't keep a translation of the old
    wording: each language then lacks the new key and still holds the old
    one, and both are reported until the translation is made again. With
    ``code``, en.json must also be up to date with the code."""
    problems = []
    english = i18n.flatten(i18n.read("en", folder))
    if code and i18n.flatten(build(i18n.read("en", folder))) != english:
        problems.append("en.json: not up to date with the window's text: run python packaging/locales.py")
    for path in sorted(folder.glob("*.json")):
        data = i18n.read(path.stem, folder)
        meta = data.get("meta", {})
        if meta.get("code") != path.stem or not meta.get("name") or not meta.get("native_name"):
            problems.append(f"{path.name}: meta needs code {path.stem!r}, name and native_name")
        texts = i18n.flatten(data)
        for key, text in texts.items():
            if key not in english:
                problems.append(f"{path.name}: {key} is no longer in en.json (its English changed or went): "
                                f"translate the new text, then delete this one")
            elif not i18n.same_placeholders(english[key], text):
                problems.append(f"{path.name}: {key} has other placeholders than the English")
            elif path.stem != "en" and any(f"{{{name}}}" in text for name in english_endings(english[key])):
                problems.append(f"{path.name}: {key} keeps an English plural ending (it shows as an 's'): "
                                f"take out {', '.join(english_endings(english[key]))}")
        for key, text in english.items():
            if path.stem != "en" and not texts.get(key):
                problems.append(f"{path.name}: {key} needs a translation: {text!r}")
    return problems


def main() -> int:
    folder = ROOT / "locales"
    if "--check" in sys.argv:
        problems = check(folder)
        print("\n".join(problems) or "The language files are fine")
        return 1 if problems else 0
    folder.mkdir(exist_ok=True)
    tree = build(i18n.read("en", folder))
    (folder / "en.json").write_text(json.dumps(tree, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"locales/en.json: {len(i18n.flatten(tree))} texts")
    return 0


if __name__ == "__main__":
    sys.exit(main())
