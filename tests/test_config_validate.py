"""Settings that end up in URLs and emulator shell commands are checked at
load: a shared settings file must not be able to aim them anywhere."""

import pytest

from farmbot.config import Config


def test_the_defaults_pass():
    Config().validate()


@pytest.mark.parametrize("set_bad, message", [
    (lambda c: setattr(c.device, "package", "com.evil; reboot"), "device.package"),
    (lambda c: setattr(c.device, "serial", "x;evil"), "device.serial"),
    (lambda c: setattr(c.bot, "update_repo", "https://evil.example/x"), "bot.update_repo"),
    (lambda c: setattr(c.notify, "telegram_token", "not-a-token"), "telegram_token"),
    (lambda c: setattr(c.ai, "ollama_url", "file:///etc/passwd"), "ai.ollama_url"),
])
def test_validate_rejects_aimed_addresses(set_bad, message):
    cfg = Config()
    set_bad(cfg)
    with pytest.raises(ValueError, match=message):
        cfg.validate()


def test_validate_accepts_real_addresses():
    cfg = Config()
    cfg.notify.telegram_token = "123456789:AAE-abc_def-1234567890abc"
    cfg.ai.ollama_url = "http://192.168.1.50:11434"
    cfg.validate()  # (no raise)


@pytest.mark.parametrize("set_ok", [
    lambda c: setattr(c.ai, "ollama_url", "localhost:11434"),  # (no http://: the AI adds it)
    lambda c: setattr(c.device, "serial", ""),  # (blank: the one found)
    lambda c: setattr(c.device, "serial", "emulator-5554"),
    lambda c: setattr(c.bot, "update_repo", ""),  # (update checks off)
])
def test_addresses_people_really_use_still_pass(set_ok):
    cfg = Config()
    set_ok(cfg)
    cfg.validate()  # (no raise)


def test_removed_discord_webhook_is_skipped_on_load(tmp_path):
    from farmbot.config import load_config

    path = tmp_path / "farmbot.toml"
    path.write_text('[notify]\ndiscord_webhook = "https://discord.com/api/webhooks/1/x"\n', encoding="utf-8")
    load_config(path)
