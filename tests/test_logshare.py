"""farmbot/logshare.py: the log made ready for a GitHub issue."""

from farmbot import logshare

NAMES = ["Ava", "Kit", "Account 2"]
PC = ["jdoe", "DESKTOP-AB12"]


def scrub(text):
    return logshare.scrub(text, NAMES, PC)


def test_personal_details_are_taken_out():
    assert scrub(r"Saved C:\Users\jdoe\Documents\x.png") == r"Saved C:\Users\<user>\Documents\x.png"
    assert scrub("C:/Users/jdoe/x and /home/jdoe") == "C:/Users/<user>/x and /home/<user>"
    assert scrub("Player name read as 'Zed K'") == "Player name read as <player>"
    assert scrub("Account: profile Ava") == "Account: profile <player>"
    assert scrub("player #2PPLQ9, clan #9QJ8LUYV2") == "player #<tag>, clan #<tag>"
    assert scrub("https://discord.com/api/webhooks/123/abc failed") == "https://discord.com/<removed> failed"
    assert scrub("from me@mail.com") == "from <email>"
    assert scrub("token 123456789:AAHdqTcvCH1vGWJxfSeofSAs0K5PALDsaw") == "token <token>"
    assert scrub("on DESKTOP-AB12 at 192.168.1.20:5555") == "on <user> at <ip>:5555"


def test_what_helps_with_a_bug_is_kept():
    for line in ("Connected to LDPlayer at 127.0.0.1:5559", "Builder attack #200 done", "what a base",
                 "Account 2 made", "COCFARM 1.5.3", "https://api.github.com/repos/a/b/releases",
                 "Deploy points at (701, 395) 10:00:00"):
        assert scrub(line) == line


def test_the_report_fits_github_newest_lines_first(tmp_path):
    today, before = tmp_path / "farmbot.log", tmp_path / "farmbot.log.2026-11-11"
    before.write_text("".join(f"2026-11-11 10:00:00,000 INFO    x: old {i} Ava\n" for i in range(3000)), "utf-8")
    today.write_text("2026-11-12 10:00:00,000 ERROR   x: new Ava\n", "utf-8")
    text, kept, total = logshare.report(NAMES, files=logshare.log_files(today), words=PC)
    assert len(text) <= logshare.GITHUB_LIMIT - 1000
    assert text.splitlines()[-2].endswith("new <player>") and "Ava" not in text
    assert 0 < kept < total and "1 error" in text and text.endswith("```")
    log = text.splitlines()
    first = log[log.index("```text") + 1]
    assert first.endswith(f"old {3000 - (kept - 1)} <player>")  # the newest of the day before
    # (Its error is above the log, from every day, even when the log had no room for it.)
    assert "- 1x new <player> (11-12 10:00)" in text
    assert text.index("**Errors (the newest first):**") < text.index("### Log")


def test_errors_are_counted():
    lines = ["2026-11-12 10:00:00,000 ERROR   x: a", "2026-11-12 10:00:01,000 INFO    x: ERROR in text",
             "2026-11-12 10:00:02,000 CRITICAL x: b"]
    assert logshare.count_errors(lines) == 2


def test_instance_names_go_but_the_emulators_own_stay():
    titles = ["LDPlayer", "LDPlayer-1", "Android Device-1", "BlueStacks App Player", "Pie64_2", "Bob's farm", "Main"]
    line = "Starting LDPlayer-1, Bob's farm and Main; Android Device-1 and Pie64_2 and BlueStacks App Player"
    assert logshare.scrub(line, [], PC, titles) == (
        "Starting LDPlayer-1, <instance> and <instance>; Android Device-1 and Pie64_2 and BlueStacks App Player")


def test_versions_are_not_taken_for_network_addresses():
    assert scrub("LDPlayer 14 14.0.29.2, MuMuPlayer 6.8.9.0") == "LDPlayer 14 14.0.29.2, MuMuPlayer 6.8.9.0"
    assert scrub("adb connect 10.0.0.5:5555, host 10.0.0.6, http://10.0.0.7/x") == (
        "adb connect <ip>:5555, host <ip>, http://<ip>/<removed>")
    assert scrub("connected to 203.0.113.5 and serial 198.51.100.9") == "connected to <ip> and serial <ip>"


def test_a_name_in_another_case_is_taken_out_too():
    # (4+ letters: any case; a short name like "Ava" stays exact-case only)
    assert logshare.scrub("ayaz farms, AYAZ wins, Ava plays", ["AYAZ", "Ava"], PC) == \
        "<player> farms, <player> wins, <player> plays"
    assert logshare.scrub("Ava and AVA", ["Ava"], PC) == "<player> and AVA"


def test_the_emulator_is_described_by_number_and_version(monkeypatch):
    from farmbot import instances
    from farmbot.config import DeviceConfig

    monkeypatch.setattr(instances, "_installed_versions",
                        lambda: {"LDPlayer 14": "14.0.29.2", "MuMuPlayer": "6.8.9.0", "BlueStacks Services": "3.0"})
    lines = logshare.emulator_section(DeviceConfig(mode="ldplayer", ldplayer="LDPlayer 14", ldplayer_index=1,
                                                   serial="127.0.0.1:5557"), farms=2)
    text = "\n".join(lines)
    assert "Plays on: LDPlayer 14 instance 2 (14.0.29.2)" in text and "127.0.0.1:5557" in text
    assert "LDPlayer 14 14.0.29.2, MuMuPlayer 6.8.9.0" in text and "Services" not in text and "Farms: 2" in text
    mumu = "\n".join(logshare.emulator_section(DeviceConfig(mode="mumu")))
    assert "MuMu instance 1 (6.8.9.0)" in mumu


def test_the_settings_say_what_is_on_and_off_and_what_changed():
    from farmbot.config import Config

    cfg = Config()
    cfg.war.enabled = True
    cfg.ranked.enabled = False
    cfg.search.min_gold = 400_000
    cfg.notify.discord_webhook = "https://discord.com/api/webhooks/1/secret"
    cfg.profiles.active = "Ava"
    text = "\n".join(logshare.settings_section(cfg))
    on, off = text.split("**Off:**")[0], text.split("**Off:**")[1].split("**Changed")[0]
    assert "- war: enabled" in on and "ranked: enabled" in off
    assert "- search.min_gold = 400000" in text and "- notify.discord_webhook = (set)" in text
    assert "profiles.active = <player>" in text and "secret" not in text and "Ava" not in text
    assert "attack.waves" not in text  # (at its default)


def test_the_report_puts_the_emulator_and_settings_above_the_log(tmp_path):
    log = tmp_path / "farmbot.log"
    log.write_text("2026-11-12 10:00:00,000 INFO    x: Starting Bob's farm\n", "utf-8")
    text, kept, _ = logshare.report([], files=[log], words=PC, titles=["Bob's farm"],
                                    sections=["### Emulator", "- Plays on: Bob's farm", "", "### Settings"])
    assert text.index("### Emulator") < text.index("### Settings") < text.index("### Log") < text.index("```text")
    assert "Bob" not in text and kept == 1


def test_problems_are_summed_up_from_every_day_kind_by_kind():
    lines = [
        "2026-11-07 17:35:06,496 ERROR   [farm 2] farmbot.bot: Cycle failed (1 in a row): BuilderError: boat not "
        "visible (at builder.py:88 to_builder) [emulator ldplayer, UI scale 1.00, window scale 0.94]",
        "2026-11-07 17:35:07,000 WARNING [farm 2] farmbot.bot: Restarting the game after a failed round",
        '  File "farmbot/bot.py", line 3, in run',  # (a traceback's: not a record)
        "2026-11-08 09:00:00,000 ERROR   [farm 3] farmbot.bot: Cycle failed (2 in a row): BuilderError: boat not "
        "visible (at builder.py:88 to_builder) [emulator ldplayer, UI scale 1.00, window scale 0.94]",
        "2026-11-08 09:00:01,000 CRITICAL farmbot: Uncaught error: KeyError: 'gold'",
        "2026-11-08 09:00:02,000 INFO    farmbot.bot: Attack 3 done",
    ]
    text = "\n".join(logshare.problems_section(lines))
    assert "### Problems (the log's days: 11-07 to 11-08)" in text
    assert ("- 2x Cycle failed (2 in a row): BuilderError: boat not visible (at builder.py:88 to_builder) "
            "(11-07 17:35 to 11-08 09:00, farms 2, 3)") in text
    assert "- 1x Uncaught error: KeyError: 'gold' (11-08 09:00)" in text
    assert "- 1x Restarting the game after a failed round (11-07 17:35, farm 2)" in text
    assert "Attack 3" not in text and "emulator ldplayer" not in text
    assert text.index("Uncaught error") < text.index("Cycle failed")  # (the newest error first)
    assert "(none)" in "\n".join(logshare.problems_section([]))


def test_hard_crashes_are_put_in_and_scrubbed(tmp_path):
    log = tmp_path / "farmbot.log"
    log.write_text("2026-11-12 10:00:00,000 INFO    x: hi\n", "utf-8")
    crash = tmp_path / "crash.log"
    crash.write_text("--- COCFARM 1.5.4 started 2026-11-12 09:00:00\n"
                     "--- COCFARM 1.5.4 started 2026-11-12 10:00:00\n"
                     "Windows fatal exception: access violation\n"
                     r'  File "C:\Users\jdoe\cocfarm\farmbot\gui.py", line 9 in show' "\n", "utf-8")
    text, _, _ = logshare.report([], files=[log], words=PC)
    assert "### Hard crashes (crash.log)" in text and "access violation" in text
    assert "started 2026-11-12 09:00" not in text  # (a start with no crash after it)
    assert "jdoe" not in text and r"C:\Users\<user>\cocfarm" in text
    crash.write_text("--- COCFARM 1.5.4 started 2026-11-12 09:00:00\n", "utf-8")
    assert "Hard crashes" not in logshare.report([], files=[log], words=PC)[0]


def test_the_emulator_section_says_what_the_device_said(monkeypatch):
    from farmbot import diag, instances
    from farmbot.config import DeviceConfig

    monkeypatch.setattr(instances, "_installed_versions", lambda: {})
    monkeypatch.setattr(diag, "facts", {"127.0.0.1:5557": {"game": "17.1.5", "display": "860x672"}})
    text = "\n".join(logshare.emulator_section(DeviceConfig(mode="ldplayer", serial="127.0.0.1:5557")))
    assert "- The device says: game 17.1.5, display 860x672" in text
    text = "\n".join(logshare.emulator_section(DeviceConfig(mode="ldplayer", serial="127.0.0.1:5559")))
    assert "The device says: (not asked yet" in text


def test_paths_start_at_cocfarms_folder():
    from pathlib import PureWindowsPath

    root = PureWindowsPath(r"C:\Users\jdoe\OneDrive\Desktop\COCFARM")
    line = (r"Saved the screen to C:\Users\jdoe\OneDrive\Desktop\COCFARM\instances\3\screens\errors\x.png;"
            r" c:/users/JDOE/onedrive/desktop/cocfarm/farmbot.toml, C:\LDPlayer\LDPlayer9\adb.exe")
    assert logshare.scrub(line, [], PC, root=root) == (
        r"Saved the screen to COCFARM\instances\3\screens\errors\x.png; COCFARM/farmbot.toml,"
        r" C:\LDPlayer\LDPlayer9\adb.exe")
    # (A folder of its own beside it isn't it.)
    assert logshare.scrub(r"C:\Users\jdoe\OneDrive\Desktop\COCFARM2\x", [], PC, root=root) == (
        r"C:\Users\<user>\OneDrive\Desktop\COCFARM2\x")


def test_names_the_log_says_are_taken_out_even_when_cocfarm_no_longer_knows_them(tmp_path):
    said = [
        "Account: profile Zed K",
        "Made profile Old Main",
        "Copied profile Old Main's settings to Alt 2",
        "Renamed profile Alt 2 to Kev (the account's name)",
        "Player name read as 'Quinn'",
        "Player name read as Rae Lee, but another profile has that name: keeping Sam",
        "Farm 3 is already playing Tess: closing the game here so it keeps the account",
        "Copying LDPlayer-1 to a new instance, Bob's farm",
        "Deleting MuMu instance 3 (my alt)",
        "Connected to Work PC at 127.0.0.1:5555",
    ]
    log = tmp_path / "farmbot.log"
    log.write_text("".join(f"2026-11-12 10:00:{i:02},000 INFO    [farm 2] farmbot.x: {line}\n"
                           for i, line in enumerate([*said, "Searching for Zed K's base, Kev, Tess, Sam"])), "utf-8")
    text, _, _ = logshare.report([], files=[log], words=PC)  # (no names given: the log's own are found)
    for name in ("Zed K", "Old Main", "Alt 2", "Kev", "Quinn", "Rae Lee", "Sam", "Tess", "Bob's farm", "my alt",
                 "Work PC"):
        assert name not in text, name
    assert "Copying LDPlayer-1 to a new instance, <instance>" in text  # (the emulator's own name stays)
    assert "Searching for <player>'s base, <player>, <player>, <player>" in text
