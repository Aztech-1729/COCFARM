"""The read-only dashboard in a browser."""

import json
import urllib.error
import urllib.request

import pytest

from farmbot import web
from farmbot.config import Config


def snapshot():
    return {"version": "9.9", "updated": "12:00:00",
            "farms": [{"farm": 1, "account": "Ava", "state": "Running", "headline": "Attacking <b>", "detail": ""}],
            "tiles": [("Today", "3 attacks", "gold 1.2M")],
            "accounts": [{"account": a, "attacks": 1, "won": "100%", "stars": "2.0", "damage": "70%",
                          "searches": "4.0", "per_hour": "1M", "dark_per_hour": "5k"} for a in ("Ava", "Max")],
            "recent": [{"time": "Nov 20 10:00", "account": "Ava", "gold": "+1", "elixir": "+2", "dark": "+3",
                        "stars": "2★"}]}


def get(url):
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.read().decode()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read().decode()


@pytest.fixture
def dashboards():
    made = []
    yield lambda *a, **kw: made.append(web.Dashboard(*a, **kw)) or made[-1]
    for d in made:
        d.close()


def test_off_by_default_and_this_pc_only():
    assert Config().web.enabled is False and Config().web.lan is False
    assert web.address(8765, False, "tok") == "http://127.0.0.1:8765/?token=tok"


def test_the_page_shows_the_farms_escaped(dashboards):
    board = dashboards(snapshot, 0, token="t")
    code, page = get(f"http://127.0.0.1:{board.port}/?token=t")
    assert code == 200 and "Farm 1 · Ava" in page and "Attacking &lt;b&gt;" in page and "<b>" not in page
    assert "Accounts side by side" in page and "Max" in page
    code, data = get(f"http://127.0.0.1:{board.port}/api?token=t")
    assert code == 200 and json.loads(data)["farms"][0]["account"] == "Ava"
    assert get(f"http://127.0.0.1:{board.port}/settings?token=t")[0] == 404
    assert get(f"http://127.0.0.1:{board.port}/")[0] == 403  # (no token, even on this PC)


def test_from_the_network_the_token_is_needed(dashboards):
    with pytest.raises(ValueError):
        web.Dashboard(snapshot, 0, lan=True, token="")
    with pytest.raises(ValueError):
        web.Dashboard(snapshot, 0, token="")
    board = dashboards(snapshot, 0, lan=True, token="s3cret", host="127.0.0.1")
    assert get(f"http://127.0.0.1:{board.port}/")[0] == 403
    assert get(f"http://127.0.0.1:{board.port}/?token=wrong")[0] == 403
    assert get(f"http://127.0.0.1:{board.port}/api?token=wrong")[0] == 403
    assert get(f"http://127.0.0.1:{board.port}/?token=s3cret")[0] == 200
    assert web.address(8765, True, "s3cret").endswith(":8765/?token=s3cret")


def test_a_broken_snapshot_is_a_500_not_a_crash(dashboards):
    def broken():
        raise RuntimeError("no")

    board = dashboards(broken, 0, token="t")
    assert get(f"http://127.0.0.1:{board.port}/?token=t")[0] == 500


def test_the_token_stays_out_of_bug_reports():
    from farmbot.logshare import settings_section

    cfg = Config()
    cfg.web.token = "s3cret-token"
    cfg.web.lan = True
    text = "\n".join(settings_section(cfg))
    assert "s3cret-token" not in text and "web.token = (set)" in text


def test_web_and_ai_are_this_pcs_settings_not_an_accounts():
    from farmbot.accounts import SHARED_SECTIONS

    assert "web" in SHARED_SECTIONS and "ai" in SHARED_SECTIONS


def test_the_window_starts_and_stops_it(tmp_path):
    import os
    import socket

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("qfluentwidgets")
    from farmbot import instances
    from farmbot.gui import FarmbotWindow, create_app

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    app = create_app()
    saved = instances.emulators, instances.choices
    instances.emulators, instances.choices = (lambda: []), (lambda cfg=None: [])
    FarmbotWindow.LAZY_PAGES, lazy = False, FarmbotWindow.LAZY_PAGES
    try:
        window = FarmbotWindow(str(tmp_path / "farmbot.toml"))
        assert window.web_server is None if hasattr(window, "web_server") else True
        window.bindings["web.port"].set(str(port))
        window.bindings["web.enabled"].set(True)
        assert window._autosave() and window.web_server is not None
        assert window.web_address.text() == f"http://127.0.0.1:{port}/?token={window.web_server.token}"
        code, page = get(window.web_address.text())
        assert code == 200 and "Farm 1" in page
        window.bindings["web.enabled"].set(False)
        assert window._autosave() and window.web_server is None and window.web_address.text() == "Off"
        window.close()
        window.deleteLater()
        app.processEvents()
    finally:
        instances.emulators, instances.choices = saved
        FarmbotWindow.LAZY_PAGES = lazy


def test_the_builders_section():
    page = web.render({**snapshot(), "builders": [("Home village 1/6 busy", [("Archer Tower → 19", "2d 4h")]),
                                                 ("B.O.B: 1 of 4 done", [])]})
    assert "<h2>Builders</h2>" in page and "Home village 1/6 busy" in page and "Archer Tower → 19" in page
    assert "2d 4h" in page and "B.O.B: 1 of 4 done" in page
    assert "Builders" not in web.render(snapshot())  # (no village data: no section)
