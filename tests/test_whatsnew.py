"""What's new: once after an update, newest first, never to a new player."""

from farmbot import whatsnew


def test_notes_since_the_last_version_shown(tmp_path):
    state = tmp_path / "update.json"
    assert whatsnew.unseen(state, "0.9.6", first_run=True) == []
    assert whatsnew.unseen(state, "0.9.6") == []  # already marked as shown
    state.write_text('{"seen": "0.9.4"}')
    assert [v for v, _ in whatsnew.unseen(state, "0.9.6")] == ["0.9.6", "0.9.5"]
    state.unlink()
    assert [v for v, _ in whatsnew.unseen(state, "0.9.6")] == ["0.9.6"]  # from before the notes: this one's


def test_every_version_has_notes_and_the_newest_is_first():
    versions = [whatsnew.parse_version(v) for v in whatsnew.NOTES]
    assert versions == sorted(versions, reverse=True) and all(whatsnew.NOTES.values())


def test_the_button_shows_the_newest_notes_this_copy_has():
    assert [v for v, _ in whatsnew.latest("0.9.5")] == ["0.9.5"]
    assert whatsnew.latest("0.0.1") == []


def test_every_change_has_a_known_kind_and_a_short_headline():
    for changes in whatsnew.NOTES.values():
        for kind, headline, _detail in changes:
            assert kind in whatsnew.KINDS
            assert headline and len(headline) <= 50 and not headline.endswith(".")
