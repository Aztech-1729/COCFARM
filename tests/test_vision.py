from farmbot.geometry import Rect, points_along, split_evenly
from farmbot.vision import match_template

from conftest import blank_screen, draw_button, draw_number, fixture, patch


def test_finds_every_copy_once():
    screen = blank_screen()
    draw_button(screen, "buttons/next", 100, 100)
    draw_button(screen, "buttons/next", 700, 400)
    matches = match_template(screen, patch(4), 0.9)
    assert sorted(m.point for m in matches) == [(130, 120), (730, 420)]


def test_region_limits_search_and_keeps_screen_coordinates():
    screen = blank_screen()
    draw_button(screen, "buttons/next", 100, 100)
    draw_button(screen, "buttons/next", 700, 400)
    matches = match_template(screen, patch(4), 0.9, Rect(600, 300, 300, 300))
    assert [m.point for m in matches] == [(730, 420)]


def test_other_buttons_do_not_match(vision):
    screen = blank_screen()
    draw_button(screen, "buttons/battle", 100, 100)
    assert vision.find(screen, "buttons/next") is None
    assert vision.find(screen, "buttons/battle").point == (130, 120)


def test_read_number(vision):
    screen = blank_screen()
    draw_number(screen, 1234567, 50, 50)
    draw_number(screen, 908, 50, 150)
    assert vision.read_number(screen, Rect(40, 40, 300, 50), "fonts/loot") == 1234567
    assert vision.read_number(screen, Rect(40, 140, 300, 50), "fonts/loot") == 908
    assert vision.read_number(screen, Rect(40, 300, 300, 50), "fonts/loot") is None


def test_a_full_height_bright_edge_beside_the_number_does_not_hide_it(vision):
    # Live, 13 Dec 2026: a bright scenery edge ran the loot region's whole
    # height beside the elixir numbers; it set the digits' usual height at
    # the region's, every digit fell under the height filter, and the loot
    # read as unreadable base after base.
    screen = blank_screen()
    draw_number(screen, 183845, 50, 50)
    screen[40:90, 260:300] = (255, 255, 255)  # the edge: the region's height, beside the digits
    assert vision.read_number(screen, Rect(40, 40, 300, 50), "fonts/loot") == 183845


def test_a_drift_nearly_the_rows_height_is_outvoted_by_the_digits(vision):
    # Live on BOB, 13 Dec 2026: a snow drift 33 px tall in a 34 px loot row,
    # beside the elixir. Taken for the digits' height it hid them; the loot
    # reader's last try takes the height most pieces stand instead.
    from farmbot.text import SCENERY

    screen = blank_screen()
    draw_number(screen, 903168, 50, 50)
    screen[41:90, 260:300] = (255, 255, 255)  # one px short of the region's height
    region = Rect(40, 40, 300, 50)
    assert vision.read_number(screen, region, "fonts/loot") != 903168  # (the usual reading misses it)
    assert vision.read_number(screen, region, "fonts/loot", SCENERY) == 903168
def test_digit_groups_catch_a_dropped_digit():
    from farmbot.text import digit_groups

    def boxes(groups):  # 10 px digits, 3 px apart, 9 px between groups
        out, x = [], 0
        for g in groups:
            for _ in range(g):
                out.append((x, 10))
                x += 13
            x += 6
        return out

    assert digit_groups(boxes([3, 3])) == [3, 3]
    assert digit_groups(boxes([1, 3, 3])) == [1, 3, 3]
    assert digit_groups([*boxes([2, 3]), (200, 10)]) == [2, 3]  # icon far right ignored
    assert digit_groups(boxes([3, 2])) is None  # "241 95": a digit went missing
    # "12 419 473" in the builder base's bar (seen Dec 2026): its first space
    # only half a digit wide, but its spaces still the widest gaps
    narrow = [(40, 5), (47, 12), (65, 14), (82, 6), (89, 12), (109, 14), (125, 10), (138, 11)]
    assert digit_groups(narrow) == [2, 3, 3]
    assert digit_groups(narrow[:-1]) is None  # (with a digit lost, the spaces fall in the wrong places)


def test_directory_name_matches_all_templates(vision):
    screen = blank_screen()
    draw_button(screen, "buttons/next", 100, 800)
    draw_button(screen, "buttons/battle", 200, 800)
    names = {m.name for m in vision.find_all(screen, "buttons")}
    assert names == {"buttons/next", "buttons/battle"}


def test_geometry_helpers():
    assert points_along((0, 0), (10, 0), 3) == [(0, 0), (5, 0), (10, 0)]
    assert points_along((0, 0), (10, 10), 1) == [(5, 5)]
    assert split_evenly(7, 3) == [3, 2, 2]
    assert sum(split_evenly(23, 4)) == 23


def test_rect_resolve_anchors_to_edges():
    assert Rect(0, -160, 0, 110).resolve(2000, 920) == Rect(0, 760, 2000, 110)
    assert Rect(-440, 0, 0, 180).resolve(1636, 920) == Rect(1196, 0, 440, 180)
    assert Rect(10, 20, 30, 40).resolve(2000, 920) == Rect(10, 20, 30, 40)


def test_adb_screenshot_reads_raw_pixels_then_falls_back_to_png():
    import struct

    import cv2
    import numpy as np

    from farmbot.device import AdbDevice

    image = np.zeros((4, 6, 3), np.uint8)
    image[1, 2] = (10, 20, 30)  # BGR
    rgba = cv2.cvtColor(image, cv2.COLOR_BGR2RGBA)
    calls = []

    def raw_runner(cmd):
        calls.append(cmd[-1])
        return struct.pack("<IIII", 6, 4, 1, 0) + rgba.tobytes()

    assert (AdbDevice("x", runner=raw_runner).screenshot() == image).all()
    assert calls == ["screencap"]

    png = cv2.imencode(".png", image)[1].tobytes()
    calls.clear()

    def png_only(cmd):
        calls.append(cmd[-1])
        return png if cmd[-1] == "-p" else b"garbage"

    device = AdbDevice("x", runner=png_only)
    assert (device.screenshot() == image).all()
    assert (device.screenshot() == image).all()
    assert calls == ["screencap", "screencap", "-p", "-p"]  # one retry, then stay on PNG
    calls.clear()

    def truncated(cmd):
        if not calls:
            calls.append(cmd[-1])
            return b""
        return raw_runner(cmd)

    assert (AdbDevice("x", runner=truncated).screenshot() == image).all()
    assert calls == ["screencap", "screencap"]


def test_a_wrongly_learned_size_falls_back_to_the_pictures_own(vision):
    screen = blank_screen()
    draw_button(screen, "buttons/next", 300, 300)
    vision.scales["buttons/next"] = 0.8  # learned once, wrongly
    assert vision.find(screen, "buttons/next") is not None
    assert vision.scales["buttons/next"] == 1.0


def test_a_button_seen_at_its_own_size_is_still_found_at_the_window_size(real_vision):
    # The Next button on an 860 x 672 screen is 0.96 of its picture, and only just
    # misses at its own size: once seen at that size (say, popping in), it must
    # not stay lost for the rest of the run.
    from conftest import fixture

    screen = fixture("scout_860x672.webp")
    real_vision.window_scale = 0.94
    real_vision.scales["buttons/next"] = 1.0
    found = real_vision.find(screen, "buttons/next")
    assert found is not None and found.w < 100
    assert real_vision.scales["buttons/next"] < 1.0


def test_an_okay_shown_at_both_sizes_is_always_tried_at_both(real_vision):
    # The Star Bonus window's Okay is the window size; the surrender Okay
    # taught the HUD size, and the Star Bonus mustn't wait for a relook.
    star = fixture("star_bonus.png")
    real_vision.window_scale = 0.94
    real_vision.scales["buttons/okay/large"] = 1.0
    real_vision._rest["buttons/okay/large"] = 5  # a relook isn't due
    assert real_vision.find(star, "buttons/okay") is None
    real_vision.two_sizes = {"buttons/okay"}
    match = real_vision.find(star, "buttons/okay")
    assert match is not None and abs(match.x - 597) < 5 and abs(match.y - 737) < 5


def test_a_button_caught_popping_in_is_found_once_it_is_there(real_vision):
    # A near miss (the search's Next still popping in) rests the fine size
    # search; the button itself, showing a moment later, mustn't go unseen for
    # the whole rest: the wait for Next gave up with it on screen.
    import cv2

    screen = fixture("scout_860x672.webp")
    real_vision.window_scale = 0.94
    assert real_vision.find(cv2.GaussianBlur(screen, (15, 15), 0), "buttons/next") is None
    assert real_vision.find(screen, "buttons/next") is not None


def test_a_picture_told_apart_by_colour_alone_is_found():
    # Equal light and dark in grey: the grey first look can't see it, so the
    # half-size look is in colour (as before the grey look).
    import numpy as np
    from farmbot import vision as V

    rng = np.random.default_rng(4)
    screen = rng.integers(90, 110, (300, 400, 3), dtype=np.uint8)
    picture = np.zeros((40, 60, 3), np.uint8)
    picture[:, :30] = (0, 0, 200)  # red, then a green of the same grey level
    picture[:, 30:] = (0, 102, 0)
    assert float(V.cv2.cvtColor(picture, V.cv2.COLOR_BGR2GRAY).std()) < V.GREY_MIN_CONTRAST
    screen[120:160, 200:260] = picture
    found = V.match_template(screen, picture, 0.85)
    assert [(m.x, m.y) for m in found] == [(230, 140)]


def test_the_grey_look_finds_what_a_full_match_does():
    import numpy as np
    from farmbot import vision as V

    rng = np.random.default_rng(5)
    screen = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    picture = rng.integers(0, 255, (30, 50, 3), dtype=np.uint8)
    screen[50:80, 60:110] = picture
    screen[200:230, 300:350] = picture
    found = V.match_template(screen, picture, 0.85)
    assert sorted((m.x, m.y) for m in found) == [(85, 65), (325, 215)]


def test_a_screen_drawn_on_since_the_last_look_is_looked_at_afresh():
    import numpy as np
    from farmbot import vision as V

    rng = np.random.default_rng(6)
    screen = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
    picture = rng.integers(0, 255, (30, 50, 3), dtype=np.uint8)
    assert V.match_template(screen, picture, 0.85) == []  # (its half-size copy is kept)
    screen[:] = rng.integers(0, 255, screen.shape, dtype=np.uint8)
    screen[50:80, 60:110] = picture
    assert [(m.x, m.y) for m in V.match_template(screen, picture, 0.85)] == [(85, 65)]
