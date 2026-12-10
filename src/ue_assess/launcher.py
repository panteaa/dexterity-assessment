"""The installed app: serves the web app on this computer and opens it in the browser.

The app built in ``packaging/`` runs this when a clinician opens it, in place of
``python -m ue_assess serve`` (a clone can run it too: ``python -m ue_assess.launcher``).
When opened it

- takes a lock in the data folder, so the app never runs twice: a second start finds
  the running copy and only opens the browser on it;
- serves the app on the loopback address, so other computers cannot reach it, on the
  port it used last time if that is free (the browser keeps display preferences per
  address), otherwise on one the system assigns;
- opens the browser and shows that it is running: on macOS as an app in the Dock, on
  Windows as an icon next to the clock. Both offer "Open in browser" and "Quit", and
  so does the app's own top bar;
- quits when asked, asking first while a recording is being analyzed. An interrupted
  analysis keeps the steps it finished; the step it was in runs again next time.

Settings, results, model files, the lock and ``app.log`` live in config.DATA_ROOT,
the user's application-data folder for the installed app.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import multiprocessing
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

from ue_assess.config import APP_NAME, DATA_ROOT, INSTALLED, PROJECT_ROOT, load_settings, settings_path, settings_problems
from ue_assess.workspace import STEPS, Workspace

# The port tried first when the app has not run before: an arbitrary choice that
# avoids the 8000 of `python -m ue_assess serve`. Any free port works.
PREFERRED_PORT = 8742
LOOPBACK = "127.0.0.1"
LOCK_FILE, STATE_FILE, LOG_FILE, PREVIOUS_LOG_FILE = "app.lock", "launcher.json", "app.log", "app.previous.log"
# How long a second start waits for the first to answer. The first start after
# installing can take minutes to answer while a virus scanner reads every file, so
# a second start waits until STARTING_S after the first one began, and at least
# FIND_RUNNING_S.
FIND_RUNNING_S, STARTING_S = 30.0, 180.0
# How long quitting waits for the server to stop and for an analysis to record that it was stopped.
STOP_SERVER_S, STOP_ANALYSIS_S = 5.0, 10.0

log = logging.getLogger("ue_assess.launcher")


class InstanceLock:
    """An exclusive lock on a file, held while the app runs.

    The operating system releases it however the program ends, including a crash,
    so it never has to be cleared by hand.
    """

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = None

    def acquire(self) -> bool:
        """Take the lock; False if another program (or another start of this one) holds it."""
        handle = open(self.path, "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            handle.close()
            return False
        self._file = handle
        return True

    def release(self) -> None:
        if self._file is None:
            return
        if sys.platform == "win32":
            import msvcrt

            self._file.seek(0)
            try:
                msvcrt.locking(self._file.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass  # closing the file below releases it as well
        self._file.close()
        self._file = None


def read_state(folder: Path) -> dict:
    """What the running app (or the last one) recorded: its port, its process number and when it started."""
    try:
        state = json.loads((folder / STATE_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def write_state(folder: Path, **values) -> None:
    path = folder / STATE_FILE
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({**read_state(folder), **values}), encoding="utf-8")
    # On Windows a file cannot be replaced while another program is reading it, which
    # a second start of the app may be doing at that moment.
    for attempt in range(20):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def bind_loopback(preferred: int | None) -> socket.socket:
    """A socket bound to the loopback address: on ``preferred`` if that port is free, otherwise on one the system assigns.

    The launcher binds it and hands it to the server, so no other program can take the
    port in between. On Windows, SO_EXCLUSIVEADDRUSE keeps any other program from
    binding the same port over it (Windows lets SO_REUSEADDR do that, so it is never
    set there); elsewhere SO_REUSEADDR lets the app take its port again right after
    quitting, as the server of `python -m ue_assess serve` does.
    """
    for port in ([preferred] if preferred else []) + [0]:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform == "win32":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((LOOPBACK, port))
        except OSError:
            sock.close()
            continue
        return sock
    raise OSError("No port on the loopback address is free.")


def app_answering(port: int, timeout: float = 2.0) -> int | None:
    """The process number of this app if it answers on ``port``, else None."""
    try:
        with urllib.request.urlopen(f"http://{LOOPBACK}:{port}/api/app", timeout=timeout) as response:
            answer = json.loads(response.read())
    except (OSError, ValueError):
        return None
    return answer.get("pid") if isinstance(answer, dict) and answer.get("name") == APP_NAME else None


def running_copy(folder: Path, wait_s: float, starting_s: float = STARTING_S, lock: InstanceLock | None = None) -> str | None:
    """The address of the copy of the app that holds the lock, once it answers.

    None if it does not answer within ``wait_s``, or, for a copy that began less than
    ``starting_s`` ago and may still be loading, until ``starting_s`` after it began.
    With ``lock``, if that copy quits meanwhile (the app was opened again right after
    Quit), this start takes the lock and gets "": it is now the one to run.
    """
    deadline = time.monotonic() + wait_s
    while True:
        state = read_state(folder)
        port, pid, began = state.get("port"), state.get("pid"), state.get("started")
        if isinstance(port, int) and pid is not None and app_answering(port) == pid:
            return f"http://{LOOPBACK}:{port}/"
        with contextlib.suppress(OSError):
            if lock is not None and lock.acquire():
                return ""
        left = deadline - time.monotonic()
        if isinstance(began, int | float) and not isinstance(began, bool) and pid is not None:
            left = max(left, began + starting_s - time.time())
        if left <= 0:
            return None
        time.sleep(0.25)


def stop_workers(wait_s: float = 3.0) -> None:
    """End the processes this program started for an analysis (one per camera, and their helper)."""
    children = multiprocessing.active_children()
    for child in children:
        child.terminate()
    deadline = time.monotonic() + wait_s
    for child in children:
        child.join(max(0.0, deadline - time.monotonic()))
        if child.is_alive():
            child.kill()
            child.join(1.0)


def stop_analysis(jobs, library: Path, wait_s: float = STOP_ANALYSIS_S) -> None:
    """Stop the analysis under way, for quitting.

    Recordings waiting their turn are dropped (they show as not analyzed). The
    recording being analyzed keeps the steps it finished. The step it was in fails
    when its workers are stopped and is set back to waiting, so it runs again next
    time. If the step does not end within ``wait_s`` (it runs in this process, with no
    worker to stop), it stays marked as running, which the app shows as waiting once
    the server has stopped.
    """
    jobs.drop_waiting()
    running = jobs.snapshot()["running"]
    stop_workers()
    if running is None:
        return
    deadline = time.monotonic() + wait_s
    while jobs.snapshot()["running"] is not None and time.monotonic() < deadline:
        time.sleep(0.05)
    if jobs.snapshot()["running"] is not None:
        return
    ws = Workspace.for_recording(library, running["patient"], running["recording"])
    cut = next((step for step in STEPS if ws.step_state(step) in ("running", "failed")), None)
    if cut is not None:
        ws.invalidate_from(cut)
        log.info("Stopped the analysis of %s / %s in its %s step.", running["patient"], running["recording"], cut)


class Launcher:
    """The server of the installed app and how the app quits; the front end below shows it to the user."""

    def __init__(self, sock: socket.socket, lock: InstanceLock, folder: Path, open_browser: bool = True,
                 interactive: bool = True) -> None:
        self.sock, self.lock, self.folder = sock, lock, folder
        self.port = sock.getsockname()[1]
        self.url = f"http://{LOOPBACK}:{self.port}/"
        self.open_on_ready = open_browser
        self.interactive = interactive
        self.app = None
        self.server = None
        self.thread: threading.Thread | None = None
        self.ready = threading.Event()
        self.stopped = threading.Event()
        # Set by the front end: how a quit that the app's Quit button asks for reaches it.
        self.wake_quit = lambda: None
        # Set by the front end: how a failure of the server is shown to the user.
        self.show_failure = lambda text: alert(text, self.interactive)
        self.quit_confirmed = False
        self.failed = False
        self._shut_down = False
        self._opening = threading.Lock()

    def start(self) -> None:
        """Start the server in the background; the browser opens once it answers."""
        self.thread = threading.Thread(target=self._serve, name="server", daemon=True)
        self.thread.start()

    def _serve(self) -> None:
        try:
            # Loaded here, not at the top: the analysis packages take seconds to load,
            # and the Dock or tray icon is up meanwhile.
            import uvicorn

            from ue_assess.server.app import create_app

            self.app = create_app(on_quit=self.request_quit)
            config = uvicorn.Config(self.app, log_config=None, log_level="warning", access_log=False, loop="asyncio",
                                    http="h11", ws="none", lifespan="off", timeout_graceful_shutdown=3)
            self.server = uvicorn.Server(config)
            threading.Thread(target=self._when_ready, name="ready", daemon=True).start()
            self.server.run(sockets=[self.sock])
        except BaseException as exc:  # the user must hear of it: there is no window for a traceback
            log.exception("The server stopped with an error.")
            self.failed = True
            if not self._shut_down:
                self.show_failure(f"{APP_NAME} could not start: {type(exc).__name__}: {exc}\n\nThe file {self.folder / LOG_FILE} "
                                  "has the details.")
        finally:
            self.stopped.set()

    def _when_ready(self) -> None:
        while not self.stopped.is_set():
            if self.server is not None and self.server.started:
                log.info("Serving %s", self.url)
                with self._opening:
                    self.ready.set()
                    wanted = self.open_on_ready
                if wanted:
                    webbrowser.open(self.url)
                return
            time.sleep(0.05)

    def open_browser(self) -> None:
        """Open the app in the default browser; if the server does not answer yet, as soon as it does."""
        with self._opening:
            if not self.ready.is_set():
                self.open_on_ready = True
                return
        webbrowser.open(self.url)

    def busy(self) -> bool:
        """Whether a recording is being analyzed or is waiting to be."""
        if self.app is None:
            return False
        jobs = self.app.state.jobs.snapshot()
        return bool(jobs["running"] or jobs["queued"])

    def may_quit(self, confirm) -> bool:
        """Whether to quit now: yes unless an analysis is under way and the user, asked through ``confirm``, says no."""
        if self.quit_confirmed or not self.busy():
            return True
        return confirm("A recording is being analyzed. Quit anyway?",
                       "Quitting stops the analysis. The steps it has finished are kept, and the rest runs when the "
                       "recording is analyzed again.")

    def request_quit(self) -> None:
        """The app's Quit button, which has already asked the user if anything was being analyzed."""
        self.quit_confirmed = True
        self.wake_quit()

    def shutdown(self) -> None:
        """Stop the server and any analysis, and give up the lock. Safe to call more than once."""
        if self._shut_down:
            return
        self._shut_down = True
        log.info("Quitting.")
        if self.server is not None:
            self.server.should_exit = True
        if self.thread is not None:
            self.thread.join(STOP_SERVER_S)
            if self.thread.is_alive() and self.server is not None:
                self.server.force_exit = True
                self.thread.join(1.0)
        if self.app is not None:
            stop_analysis(self.app.state.jobs, load_settings().library)
        # The analysis thread may have started on a recording that a finished one sent
        # back to calibration; its workers go too.
        stop_workers()
        try:
            write_state(self.folder, pid=None)
        except OSError:
            log.exception("Could not record that the app stopped.")  # a later start finds no answer on the port instead
        self.lock.release()
        # Flushed now, because on macOS the app ends without Python's normal exit. The
        # log stays open because Python's own output goes into it too.
        for handler in logging.getLogger().handlers:
            handler.flush()


# ---- messages to the user -------------------------------------------------------

def alert(text: str, interactive: bool = True) -> None:
    """Tell the user something went wrong, in a window: the installed app has no terminal."""
    log.error(text)
    if not interactive or sys.platform not in ("darwin", "win32"):
        print(text, file=sys.stderr)
    elif sys.platform == "darwin":
        _mac_dialog(text, "", buttons=("OK",))
    else:
        _windows_box(text, 0x10)  # MB_ICONERROR


def _windows_box(text: str, style: int) -> int:
    import ctypes

    # MB_TOPMOST | MB_SETFOREGROUND: the app has no window of its own for the dialog to appear in front of.
    return ctypes.windll.user32.MessageBoxW(None, text, APP_NAME, style | 0x40000 | 0x10000)


def _windows_confirm(question: str, detail: str) -> bool:
    return _windows_box(f"{question}\n\n{detail}", 0x4 | 0x30) == 6  # MB_YESNO | MB_ICONWARNING; IDYES


def _mac_dialog(question: str, detail: str, buttons: tuple[str, ...]) -> int:
    """Show a dialog on the main thread; the index of the button pressed."""
    import AppKit

    AppKit.NSApplication.sharedApplication()
    AppKit.NSApp.activateIgnoringOtherApps_(True)
    dialog = AppKit.NSAlert.alloc().init()
    dialog.setMessageText_(question)
    dialog.setInformativeText_(detail)
    for button in buttons:
        dialog.addButtonWithTitle_(button)
    return int(dialog.runModal()) - AppKit.NSAlertFirstButtonReturn


def _mac_confirm(question: str, detail: str) -> bool:
    return _mac_dialog(question, detail, buttons=("Quit", "Cancel")) == 0


# ---- front ends: how the running app shows itself -----------------------------

def run_mac(launcher: Launcher) -> None:
    """A Dock app without a window: the Dock icon shows that it is running; clicking it opens the browser again.

    The app menu and the Dock icon's menu have "Open in Browser" and Quit; logging out
    or shutting down quits it like any app.
    """
    import AppKit
    import Foundation
    import objc
    from PyObjCTools import AppHelper

    class Delegate(Foundation.NSObject, protocols=[objc.protocolNamed("NSApplicationDelegate")]):
        def applicationDidFinishLaunching_(self, notification):
            launcher.start()

        def applicationShouldHandleReopen_hasVisibleWindows_(self, application, visible):
            launcher.open_browser()
            return False

        def applicationDockMenu_(self, application):
            return dock_menu

        def applicationShouldTerminate_(self, application):
            if not launcher.may_quit(_mac_confirm):
                return AppKit.NSTerminateCancel
            launcher.shutdown()
            return AppKit.NSTerminateNow

        def openInBrowser_(self, sender):
            launcher.open_browser()

    application = AppKit.NSApplication.sharedApplication()
    delegate = Delegate.alloc().init()
    application.setDelegate_(delegate)
    # A process without a window is put to sleep by App Nap after a while, which would
    # slow the server and the analysis it runs.
    activity = Foundation.NSProcessInfo.processInfo().beginActivityWithOptions_reason_(
        Foundation.NSActivityUserInitiatedAllowingIdleSystemSleep, "Serving the app and analyzing recordings")

    def item(title: str, action: str, key: str = "", target=delegate):
        entry = AppKit.NSMenuItem.alloc().initWithTitle_action_keyEquivalent_(title, action, key)
        if target is not None:
            entry.setTarget_(target)
        return entry

    menu_bar, app_menu, dock_menu = AppKit.NSMenu.alloc().init(), AppKit.NSMenu.alloc().init(), AppKit.NSMenu.alloc().init()
    app_menu.addItem_(item("Open in Browser", "openInBrowser:", "o"))
    app_menu.addItem_(AppKit.NSMenuItem.separatorItem())
    app_menu.addItem_(item(f"Quit {APP_NAME}", "terminate:", "q", target=None))
    holder = AppKit.NSMenuItem.alloc().init()
    holder.setSubmenu_(app_menu)
    menu_bar.addItem_(holder)
    application.setMainMenu_(menu_bar)
    dock_menu.addItem_(item("Open in Browser", "openInBrowser:"))

    launcher.wake_quit = lambda: AppHelper.callAfter(application.terminate_, None)

    def failed(text: str) -> None:
        def show() -> None:
            _mac_dialog(text, "", buttons=("OK",))
            launcher.quit_confirmed = True
            application.terminate_(None)
        AppHelper.callAfter(show)

    launcher.show_failure = failed
    AppHelper.runEventLoop(installInterrupt=False)
    del activity  # kept until the run loop ends


def run_windows(launcher: Launcher) -> None:
    """An icon next to the clock: clicking it opens the browser again; its menu has Quit."""
    import pystray
    from PIL import Image

    def open_app(icon, item) -> None:
        launcher.open_browser()

    def quit_app(icon, item) -> None:
        if launcher.may_quit(_windows_confirm):
            icon.stop()

    icon = pystray.Icon(APP_NAME, Image.open(PROJECT_ROOT / "packaging" / "icon.png"), f"{APP_NAME} is running",
                        menu=pystray.Menu(pystray.MenuItem("Open in browser", open_app, default=True),
                                          pystray.MenuItem("Quit", quit_app)))
    launcher.wake_quit = icon.stop

    def failed(text: str) -> None:
        _windows_box(text, 0x10)
        icon.stop()

    launcher.show_failure = failed

    def setup(icon) -> None:
        icon.visible = True
        launcher.start()

    icon.run(setup=setup)
    launcher.shutdown()


def run_headless(launcher: Launcher) -> None:
    """No icon: for the build's smoke test and for systems without one. Quits on the app's Quit button or Ctrl+C."""
    done = threading.Event()
    launcher.wake_quit = done.set
    launcher.start()
    try:
        while not done.wait(0.2) and not launcher.stopped.is_set():
            pass
    except KeyboardInterrupt:
        pass
    launcher.shutdown()


def _start_log(folder: Path) -> None:
    """Keep this run's messages in app.log and the last run's in app.previous.log, in the data folder.

    The installed app has no terminal: what Python would print there goes into the log.
    The log names folders and errors, which can include patients' names, and stays on
    this computer like the results.
    """
    path = folder / LOG_FILE
    try:
        if path.exists():
            os.replace(path, path.with_name(PREVIOUS_LOG_FILE))
    except OSError:
        pass  # kept open by something else; this run's messages are added after the last run's
    handler = logging.FileHandler(path, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.basicConfig(level=logging.INFO, handlers=[handler], force=True)
    logging.getLogger("uvicorn").setLevel(logging.WARNING)
    if INSTALLED or sys.stdout is None:
        sys.stdout = sys.stderr = handler.stream


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog=APP_NAME, description="Serve the app on this computer and open it in the browser.")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    parser.add_argument("--headless", action="store_true",
                        help="no Dock or tray icon and no dialogs; quit with the app's Quit button or Ctrl+C")
    # Older macOS versions add a -psn_... argument when the app is opened from the Finder.
    args, _ = parser.parse_known_args(argv)
    interactive = not args.headless
    folder = DATA_ROOT
    try:
        folder.mkdir(parents=True, exist_ok=True)
        lock = InstanceLock(folder / LOCK_FILE)
        held = lock.acquire()
    except OSError as exc:
        alert(f"{APP_NAME} cannot use its folder {folder} ({exc}).", interactive)
        return 1
    if not held:
        url = running_copy(folder, FIND_RUNNING_S, lock=lock)
        if url is None:
            alert(f"{APP_NAME} is already running but does not answer. Wait a minute and open it again; if that does not "
                  "help, restart the computer.", interactive)
            return 1
        if url:
            if not args.no_browser:
                webbrowser.open(url)
            return 0
        # The running copy has quit meanwhile and this start now holds the lock, so it runs the app.
    _start_log(folder)
    problems = settings_problems(load_settings())
    if problems:
        alert(f"The settings in {settings_path()} cannot be used. Correct them there, or delete the file to start again "
              "from the defaults.\n\n" + "\n".join(problems), interactive)
        lock.release()
        return 1
    last = read_state(folder).get("port")
    try:
        sock = bind_loopback(last if isinstance(last, int) and 0 < last < 65536 else PREFERRED_PORT)
    except OSError as exc:
        alert(f"{APP_NAME} could not start: {exc}", interactive)
        lock.release()
        return 1
    launcher = Launcher(sock, lock, folder, open_browser=not args.no_browser, interactive=interactive)
    # A second start uses these to find this copy and to wait for it while it loads (running_copy).
    write_state(folder, port=launcher.port, pid=os.getpid(), started=time.time())
    if args.headless:
        run_headless(launcher)
    elif sys.platform == "darwin":
        run_mac(launcher)
    elif sys.platform == "win32":
        run_windows(launcher)
    else:
        run_headless(launcher)
    code = 1 if launcher.failed else 0
    if INSTALLED:
        # Everything is stopped and saved. Python's own exit would still wait for the
        # threads of an analysis that was cut off.
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
