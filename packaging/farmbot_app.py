"""Entry point of COCFARM.exe (built by packaging/build.py).

Double-clicking the exe opens the window. The exe works from its own
folder, so farmbot.toml, templates/, attacks.csv and screens/ sit next to
it whatever the shortcut's start folder. With no console, output goes to
farmbot.log there instead.
"""

import os
import sys
import traceback


def main() -> int:
    if getattr(sys, "frozen", False):
        os.chdir(os.path.dirname(sys.executable))
    if sys.stdout is None or sys.stderr is None:  # windowed exe: no console
        log = open("farmbot.log", "a", encoding="utf-8", buffering=1)  # noqa: SIM115 - process-wide output stream
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log
    args = sys.argv[1:]
    gui = not args or args[0] == "gui"
    try:
        if args == ["--self-test"]:
            return self_test()
        if gui:
            from farmbot import splash

            splash.show()  # first thing: loading the rest takes a while
        from farmbot.cli import main as cli_main

        code = cli_main(args or ["gui"])
        problem = "COCFARM stopped while starting."
    except Exception as exc:
        traceback.print_exc()
        code, problem = 1, f"COCFARM couldn't start: {exc}"
    if gui and code:
        return rescue(problem, code)
    return code


def rescue(problem: str, code: int) -> int:
    """The window never showed: offer to go back a version or download
    COCFARM again (farmbot/recovery.py), rather than just vanishing."""
    try:
        from farmbot import recovery

        if recovery.settled():  # (it did start, and this is how it closed; or the card asked already)
            return code
        answer = recovery.offer(problem)
        return code if answer is None else answer
    except Exception:  # (nothing more to try)
        traceback.print_exc()
        return code


def self_test() -> int:
    """Build the whole window and read the shipped pictures, then exit.
    Run by CI against the built exe to catch missing files or modules."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from farmbot import catalog
    from farmbot.gui import FarmbotWindow, PAGES, create_app
    from farmbot.vision import TemplateLibrary

    app = create_app()
    window = FarmbotWindow("selftest.toml")
    for page in PAGES:
        window.show_page(page)
        app.processEvents()
    window.close()
    library = TemplateLibrary("templates")
    assert not catalog.missing(library, required_only=True), "shipped pictures missing"
    from farmbot import cvcheck  # OpenCV's binary loads, with all COCFARM uses (it's trimmed)

    assert not cvcheck.missing(), f"OpenCV lacks {cvcheck.missing()}"

    import av
    import onnxruntime as ort

    # Check native extensions even when this machine has no emulator or downloaded model.
    ort.disable_telemetry_events()
    assert "CPUExecutionProvider" in ort.get_available_providers()
    from farmbot.vision52 import Detector

    Detector("cpu")  # Verify packaged models, class order, and native runtime.
    assert av.CodecContext.create("h264", "r").is_decoder
    print("self-test ok")
    return 0


if __name__ == "__main__":
    sys.exit(main())
