"""The Farms page's limit field, in the real window offscreen."""
import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qfluentwidgets")


def test_the_limit_field_saves_checks_and_is_shared(tmp_path, monkeypatch):
    from farmbot import gui, instances
    from farmbot.config import Config, save_config

    monkeypatch.setattr(instances, "emulators", list)
    monkeypatch.setattr(instances, "choices", lambda cfg=None: [])
    app = gui.create_app()
    save_config(Config(), tmp_path / "farmbot.toml")
    window = gui.FarmbotWindow(str(tmp_path / "farmbot.toml"))
    try:
        page = window.farms_page
        assert page.maximum.text() == "0" and window.farm_queue.limit == 0
        page.maximum.setText("2")
        assert window.farm_queue.limit == 2 and instances.active_limit(tmp_path) == 2
        for bad in ["13", "", "-1", "two", "9" * 50]:
            page.maximum.setText(bad)
            assert window.farm_queue.limit == 2 and instances.active_limit(tmp_path) == 2
        window.farm_queue.set_limit(3)  # set in another farm's window
        page.refresh()
        assert page.maximum.text() == "3"
    finally:
        window.close()
        app.processEvents()
