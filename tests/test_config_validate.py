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
    (lambda c: setattr(c.notify, "discord_webhook", "http://127.0.0.1:9/hook"), "discord_webhook"),
    (lambda c: setattr(c.notify, "discord_webhook", "https://example.com/api/webhooks/1/x"), "discord_webhook"),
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
    cfg.notify.discord_webhook = "https://discord.com/api/webhooks/123456789012345678/abcdef"
    cfg.notify.telegram_token = "123456789:AAE-abc_def-1234567890abc"
    cfg.ai.ollama_url = "http://192.168.1.50:11434"
    cfg.validate()  # (no raise)
