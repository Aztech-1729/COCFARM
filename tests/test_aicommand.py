"""Settings changed by a sentence (farmbot/aicommand.py): the model faked."""

import json

import pytest

from farmbot import ai, aicommand
from farmbot.aicommand import Setting

SETTINGS = [
    Setting("search.min_gold", "At least this much gold", "amount", "300,000"),
    Setting("search.max_searches", "Searches at most", "int", "50", 1, 1000),
    Setting("attack.placement", "Troops go", "text", "spread",
            choices={"spread": "Spread", "loot": "Toward the loot", "layout": "By the base"}),
    Setting("schedule.breaks", "Take breaks", "bool", False),
    Setting("schedule.break_play_min", "Every", "int", "30", 1, 1440, help="Minutes of play",
            needs="schedule.breaks"),
    Setting("schedule.break_every_min", "Every", "int", "15", 1, 500, help="Attacks"),
    Setting("schedule.active_hours", "Hours", "hours", [9, 10]),
    Setting("notify.telegram_token", "Telegram bot token", "text", "123456:secret"),
]


def _answer(changes, note="ok"):
    return json.dumps({"changes": [{"setting": k, "value": v} for k, v in changes], "note": note})


def test_changes_checked_and_shown_as_the_window_shows_them():
    got = aicommand.read_answer(_answer([("search.min_gold", 600000), ("attack.placement", "loot"),
                                         ("schedule.breaks", "true"), ("schedule.active_hours", [18, 19])]),
                                SETTINGS)
    assert got.changes == {"search.min_gold": "600,000", "attack.placement": "loot", "schedule.breaks": True,
                           "schedule.active_hours": [18, 19]}
    assert not got.refused and got.note == "ok"


def test_what_cant_be_set_is_refused():
    got = aicommand.read_answer(_answer([("search.max_searches", 5000), ("attack.placement", "center"),
                                         ("notify.telegram_token", "999:elsewhere"),
                                         ("bot.no_such_thing", 1), ("schedule.breaks", "maybe")]), SETTINGS)
    assert got.changes == {}
    assert len(got.refused) == 5
    assert any("1 to 1000" in r for r in got.refused) and any("choices" in r for r in got.refused)
    assert any(r.startswith("notify.telegram_token") for r in got.refused)  # (personal: never)


def test_unchanged_values_arent_proposed():
    got = aicommand.read_answer(_answer([("search.min_gold", "300k"), ("search.max_searches", 50)]), SETTINGS)
    assert got.changes == {}


def test_a_dict_of_changes_and_words_around_the_json_are_taken():
    text = 'Sure! {"changes": {"search.min_gold": "1.2m"}, "note": "done"} Hope that helps.'
    assert aicommand.read_answer(text, SETTINGS).changes == {"search.min_gold": "1,200,000"}


def test_an_answer_not_json_is_told():
    with pytest.raises(ai.AIError):
        aicommand.read_answer("I would set the gold higher.", SETTINGS)


def test_the_prompt_leaves_out_personal_settings_and_explains_shared_titles():
    text = aicommand.prompt(SETTINGS)
    assert "telegram" not in text.lower() and "123456:secret" not in text
    assert "Every (lowest) - Minutes of play" in text and "only with schedule.breaks on" in text
    assert "Troops go (text, choices: spread=Spread; loot=Toward the loot" in text
    assert "At least this much gold (amount)" in text  # (a title of its own: no explanation)
    assert aicommand.label(SETTINGS[4], SETTINGS) == "Every (lowest) - Minutes of play"


def test_ask_goes_through_the_model(monkeypatch):
    seen = {}

    def chat(base, model, messages, timeout, json_answer=False, context=0):
        seen.update(model=model, messages=messages, json_answer=json_answer)
        return _answer([("attack.placement", "layout")])

    monkeypatch.setattr(ai, "chat", chat)
    got = aicommand.ask("http://localhost:11434", "qwen3", "troops by the base", SETTINGS)
    assert got.changes == {"attack.placement": "layout"}
    assert seen["json_answer"] and seen["messages"][-1] == {"role": "user", "content": "troops by the base"}
    assert "Troops go" in seen["messages"][0]["content"]


def test_first_sentence():
    assert aicommand.first_sentence("Bases offering less are skipped. More text.") == "Bases offering less are skipped"
    assert len(aicommand.first_sentence("word " * 60)) <= aicommand.HELP_LENGTH


def test_personal_device_and_network_settings_are_never_offered():
    for path in ("notify.telegram_token", "device.serial", "ai.model", "web.lan", "web.port", "web.enabled"):
        assert not aicommand.allowed(path), path
    assert aicommand.allowed("search.min_gold")
