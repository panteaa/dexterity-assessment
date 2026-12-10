"""The web app in a real browser: the recording page, the settings and the set-up, and what a clinician relies on in them.

The patient's page, with its comparison, report and chat, is tested in tests/test_webapp_patient.py, which uses the
browser and the helpers of this file.

Opt-in, because it needs a browser: ``python -m pytest --browser``. The browser is the
program named by UE_ASSESS_CHROME, or else Google Chrome or Chromium in their usual
install locations. Without ``--browser``, or without a browser, the tests are
skipped and say why. The app is served by its own server on a free port chosen by
the system, from a results folder built here out of synthetic recordings, with
stand-ins for the hand detectors, the camera calibration and the reading of the
test. The browser runs headless with a profile of its own, can reach this computer
only, and is driven over its DevTools protocol through a pipe, so it opens no port.
"""

import contextlib
import json
import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pytest

from synthetic import FRONT, NO_QUIRKS, OPEN, SIDE, WORK_CENTER, Hand, detect, sway, write_recording
from ue_assess import pipeline, tasks
from ue_assess.config import Settings, settings_problems
from ue_assess.io.data_folders import scan_data_folders
from ue_assess.model import ESTIMATED, Event, TaskResult, Trial, Value
from ue_assess.workspace import Workspace

# The narrowest phone the app is laid out for, and a laptop screen.
WIDTHS = (390, 1440)
# Seconds to wait for the browser to answer, and for a page to show what it is waiting for.
ANSWER_S = 30.0
PAGE_S = 20.0
# Seconds to wait for the server to answer. It loads the analysis code first, which took 19 s on a busy computer.
SERVER_S = 60.0
CHROME_COMMANDS = ("google-chrome", "google-chrome-stable", "chromium", "chromium-browser")
CHROME_APPS = ("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", "/Applications/Chromium.app/Contents/MacOS/Chromium")

PATIENT = "P1"
# The recordings, by when they were made: two analyzed; one analyzed and its review changed afterward outside the
# app, so that its result is older than the review; and one not analyzed.
DAYS = {"first": datetime(2026, 3, 2, 10, 0), "second": datetime(2026, 3, 9, 10, 0), "changed": datetime(2026, 3, 16, 10, 0),
        "waiting": datetime(2026, 3, 23, 10, 0)}
# The test each recording's folder is named for. The second's is not the one in its video, so the clinician is asked
# to confirm the test.
FOLDERS = {"first": "9HPT", "second": "BBT", "changed": "9HPT", "waiting": "9HPT"}
# The time to complete that the stand-in reading finds in each.
SCORES = {"first": 1.4, "second": 1.2, "changed": 1.3}
# The patient's right hand does the test; someone else's left hand stays in view nearby.
HANDS = (Hand("right", sway(WORK_CENTER, (0.12, 0.10, 0.05), 3.0), **OPEN),
         Hand("left", sway((0.50, -0.20, 0.10), (0.03, 0.03, 0.02), 4.0), **OPEN))
NOTE = "The board was moved during the recording, by up to 14 mm."
REMARK = "The recording holds 3 attempts at the test; attempt 3 is the one reported."
# A reason of the score and of a count, which the first check says again; and a reason of a count with which the
# second check begins, but which it does not say again, as it goes on with more than its request.
WHY = "The timed part was taken to start with the first peg put in, at 0.6 s, though a hand was seen at the pegs before that, at 0.2 s."
BOTH = "Pegs were put in by both hands."
CHECKS = (f"{WHY} Please check it.", f"{BOTH} The left hand put in 1 and the right hand 2. Please check whether both hands were used.")


# ---------------------------------------------------------------------------
# The browser
# ---------------------------------------------------------------------------


def find_chrome() -> str | None:
    """The browser to run: the one UE_ASSESS_CHROME names, else Google Chrome or Chromium as usually installed."""
    if os.environ.get("UE_ASSESS_CHROME"):
        return os.environ["UE_ASSESS_CHROME"]
    found = [shutil.which(command) for command in CHROME_COMMANDS] + [app for app in CHROME_APPS if Path(app).is_file()]
    return next(filter(None, found), None)


class Chrome:
    """A headless Chrome or Chromium with one page, driven over the DevTools protocol.

    Commands go to the browser through a pipe as JSON messages ended by a zero byte
    (``--remote-debugging-pipe``: it reads them from its file descriptor 3 and
    answers on 4). ``errors`` collects what the page's scripts throw or log as errors.
    ``home`` is the address of the app, which the routes given to ``open`` follow.
    """

    def __init__(self, program: str, profile: Path, home: str) -> None:
        commands, answers = os.pipe(), os.pipe()
        flags = ["--headless", "--remote-debugging-pipe", f"--user-data-dir={profile}", "--no-first-run", "--no-default-browser-check",
                 "--disable-extensions", "--disable-background-networking", "--disable-component-update", "--disable-sync",
                 "--mute-audio", "--hide-scrollbars", "--host-resolver-rules=MAP * ~NOTFOUND , EXCLUDE 127.0.0.1", "about:blank"]
        # The shell hands the two pipe ends to the browser as descriptors 3 and 4.
        self.process = subprocess.Popen(["/bin/sh", "-c", f'exec "$0" "$@" 3<&{commands[0]} 4>&{answers[1]}', program, *flags],
                                        pass_fds=(commands[0], answers[1]), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                        start_new_session=True)
        self.profile, self.home = profile, home
        os.close(commands[0])
        os.close(answers[1])
        self.to_browser, self.from_browser = commands[1], answers[0]
        self.received, self.count, self.errors = b"", 0, []
        try:
            page = self.send("Target.createTarget", url="about:blank")["targetId"]
            self.session = self.send("Target.attachToTarget", targetId=page, flatten=True)["sessionId"]
            self.page("Runtime.enable")
        except BaseException:
            # A browser that does not answer is not left running.
            self.close()
            raise

    def _receive(self, timeout: float) -> dict | None:
        """The next message from the browser, or None when none came within ``timeout`` seconds."""
        while b"\0" not in self.received:
            if not select.select([self.from_browser], [], [], timeout)[0]:
                return None
            chunk = os.read(self.from_browser, 1 << 20)
            if not chunk:
                raise ConnectionError("the browser has closed")
            self.received += chunk
        message, _, self.received = self.received.partition(b"\0")
        return json.loads(message)

    def _note(self, message: dict) -> None:
        params = message.get("params", {})
        if message.get("method") == "Runtime.exceptionThrown":
            details = params["exceptionDetails"]
            self.errors.append(details.get("exception", {}).get("description") or details.get("text", ""))
        elif message.get("method") == "Runtime.consoleAPICalled" and params["type"] in ("error", "assert"):
            self.errors.append(" ".join(str(arg.get("value", arg.get("description", ""))) for arg in params["args"]))

    def send(self, method: str, session: str | None = None, **params) -> dict:
        """Send a command to the browser, or with ``session`` to its page, and return the answer."""
        self.count += 1
        message = {"id": self.count, "method": method, "params": params} | ({"sessionId": session} if session else {})
        data = json.dumps(message).encode() + b"\0"
        while data:
            data = data[os.write(self.to_browser, data):]
        deadline = time.monotonic() + ANSWER_S
        while (answer := self._receive(max(0.0, deadline - time.monotonic()))) is not None:
            if answer.get("id") == self.count:
                if "error" in answer:
                    raise RuntimeError(f"{method}: {answer['error']['message']}")
                return answer.get("result", {})
            self._note(answer)
        raise TimeoutError(f"the browser did not answer {method}")

    def page(self, method: str, **params) -> dict:
        return self.send(method, self.session, **params)

    def settle(self, seconds: float = 0.3) -> None:
        """Let the page run for a moment, taking in what it reports meanwhile."""
        deadline = time.monotonic() + seconds
        while (message := self._receive(max(0.0, deadline - time.monotonic()))) is not None:
            self._note(message)

    def js(self, expression: str):
        """The value of a JavaScript expression in the page; a promise is waited for."""
        answer = self.page("Runtime.evaluate", expression=expression, awaitPromise=True, returnByValue=True)
        if "exceptionDetails" in answer:
            raise RuntimeError(answer["exceptionDetails"].get("exception", {}).get("description") or answer["exceptionDetails"]["text"])
        return answer["result"].get("value")

    def wait_for(self, expression: str):
        """Wait until a JavaScript expression is true in the page, and return its value."""
        deadline = time.monotonic() + PAGE_S
        while not (value := self.js(expression)):
            if time.monotonic() > deadline:
                raise TimeoutError(f"the page never showed {expression}")
            self.settle(0.1)
        return value

    def open(self, route: str, ready: str, width: int = 1440) -> None:
        """Load the app afresh at a route, in a window ``width`` pixels wide, and wait until an element matches the CSS
        selector ``ready``."""
        self.page("Emulation.setDeviceMetricsOverride", width=width, height=900, deviceScaleFactor=1, mobile=False)
        self.page("Page.navigate", url="about:blank")
        self.page("Page.navigate", url=self.home + route)
        self.wait_for(f"!!document.querySelector({json.dumps(ready)})")
        self.settle()

    def lines(self, selector: str) -> list[str]:
        """The lines of text the first element that matches ``selector`` shows, blank ones left out."""
        return [line for line in self.js(f"document.querySelector({json.dumps(selector)})?.innerText ?? ''").split("\n") if line.strip()]

    def click(self, selector: str, text: str = "") -> None:
        """Click the first element that matches ``selector`` and, if given, has exactly ``text`` as its text."""
        clicked = self.js(f"""(() => {{ const found = [...document.querySelectorAll({json.dumps(selector)})]
            .find((element) => !{json.dumps(text)} || element.textContent.trim() === {json.dumps(text)});
            found?.click(); return !!found; }})()""")
        assert clicked, f"nothing to click: {selector} {text}"
        self.settle(0.2)

    def close(self) -> None:
        """Close the browser, leave none of its processes running, and remove its profile."""
        with contextlib.suppress(OSError, RuntimeError, TimeoutError):
            self.send("Browser.close")
        with contextlib.suppress(subprocess.TimeoutExpired):
            self.process.wait(10)
        # The browser's helper processes share its process group.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(self.process.pid, signal.SIGKILL)
        self.process.wait()
        os.close(self.to_browser)
        os.close(self.from_browser)
        shutil.rmtree(self.profile, ignore_errors=True)


# ---------------------------------------------------------------------------
# The app: synthetic recordings, analyzed with stand-ins for what needs models or an apparatus
# ---------------------------------------------------------------------------


def identify(scene, skeleton, hint, chosen):
    """The test is recognized at once."""
    return chosen or "9HPT", {"score": 1.0}, {"clinician": chosen, "folder_hint": hint, "detected": "9HPT", "scores": {"9HPT": 1.0},
                                              "source": "clinician" if chosen else "detected"}


def reading(score_s: float):
    """A reading of the Nine-Hole Peg Test that finds three attempts, made by another person, by a hand not known
    whose and by the patient; in the patient's, two pegs put in and taken out in ``score_s`` seconds; a peg put in
    before the start and one put in by another person's hand in the timed part (listed, not counted); a note, a
    remark and two things to check in the video, the first of them about a reason of the score and of a count, the
    second beginning with a reason of a count."""
    def analyze(task, scene, skeleton, apparatus, review, rules):
        def event(kind, t, site, **evidence):
            return Event(kind, t, t - 0.05, t + 0.05, site=site, confidence="confirmed", hand="right", evidence=evidence)
        start = 0.4
        return TaskResult(
            task="9HPT", apparatus={},
            events=[event("insert", 0.2, 0, counted=False, why_not_counted=tasks.BEFORE_START), event("insert", 0.6, 0),
                    event("insert", 0.8, 1), event("insert", 1.0, 2, counted=False, why_not_counted=tasks.BY_ANOTHER_PERSON),
                    event("remove", 1.1, 0), event("remove", start + score_s - 0.1, 1)],
            trial=Trial(start, start + score_s, (start - 0.05, start + 0.05), (start + score_s - 0.05, start + score_s + 0.05),
                        status="completed", progress="2 placed, 2 taken out"),
            outcome_label="Time to complete", outcome=Value(score_s, "s", ESTIMATED, ["No start signal is recorded.", WHY]),
            counts={"pegs_placed": Value(2.0, "pegs", ESTIMATED, [WHY]), "pegs_removed": Value(2.0, "pegs", ESTIMATED, [BOTH])},
            working_hand="right", working_hand_index=next((i for i, hand in enumerate(skeleton.hands) if hand.side == "right"), None),
            notes=[NOTE], remarks=[REMARK], checks=list(CHECKS),
            attempts=[{"start": 0.0, "end": 0.1, "status": "completed", "progress": "1 placed, 1 taken out", "by": "another person"},
                      {"start": 0.2, "end": 0.3, "status": "stopped early", "progress": "1 placed", "by": "unknown"},
                      {"start": start, "end": start + score_s, "status": "completed", "progress": "2 placed, 2 taken out",
                       "by": "patient"}])
    return analyze


def build(folder: Path) -> tuple[Path, dict[str, str]]:
    """Write the recordings and analyze all but the last; return the settings file and each recording's id by its name in DAYS."""
    data, library = folder / "data", folder / "library"
    truths = {name: write_recording(data / PATIENT / FOLDERS[name] / f"recording_{day:%Y%m%d_%H%M%S}", HANDS, frames=120, scale=0.5,
                                    quirks=NO_QUIRKS, epoch_ms=day.timestamp() * 1000.0) for name, day in DAYS.items()}
    settings = Settings(data_folders=[str(data)], library_folder=str(library), models_folder=str(folder / "models"),
                        camera_names={SIDE: "window"})
    settings_file = folder / "settings.json"
    settings_file.write_text(json.dumps(asdict(settings)))
    entries = {entry.folder.name: entry for entry in scan_data_folders(settings.data_roots())[0].recordings}
    ids = {name: entries[truth.folder.name].id for name, truth in truths.items()}

    def detected(truth):
        def step(recording, ws, settings, progress):
            for serial in recording.cameras:
                detect(truth, serial, pixel_noise=0.5).save(ws.hands(serial))
            return "hands found"
        return step

    def calibrated(truth):
        def step(recording, ws, settings, progress, entry):
            truth.rig().save(ws.path("calibration.json"))
            return "from the synthetic scene"
        return step

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("UE_ASSESS_SETTINGS", str(settings_file))
        patch.setattr(tasks, "identify", identify)
        for name, score in SCORES.items():
            patch.setitem(pipeline.STEP_FUNCTIONS, "hands", detected(truths[name]))
            patch.setitem(pipeline.STEP_FUNCTIONS, "calibration", calibrated(truths[name]))
            patch.setattr(tasks, "analyze", reading(score))
            pipeline.process_recording(entries[truths[name].folder.name], settings)
    # A mark without a note; and another hand entered for a recording after its analysis, as if by editing its file.
    Workspace.for_recording(library, PATIENT, ids["first"]).save_review({"marks": [{"t": 1.0, "label": "regrasp"}]})
    Workspace.for_recording(library, PATIENT, ids["changed"]).save_review({"hand": "left"})
    return settings_file, ids


class App:
    """The app as the tests reach it: in the browser, at the addresses of its views, and through its API."""

    def __init__(self, browser: Chrome, settings_file: Path, ids: dict[str, str]) -> None:
        self.browser, self.settings_file, self.ids = browser, settings_file, ids

    def recording(self, name: str, tab: str | None = "overview") -> str:
        """The address of a recording's page, on one of its tabs; with None, on the tab that was shown last."""
        return f"#/patient/{PATIENT}/recording/{self.ids[name]}" + (f"?tab={tab}" if tab else "")

    def selection(self, view: str, *names: str) -> str:
        return f"#/patient/{PATIENT}/{view}?ids={','.join(self.ids[name] for name in names)}"

    def api(self, path: str, body: dict | None = None) -> tuple[int, dict]:
        """The status and the answer of the server's API at ``path``; with a ``body``, to a POST."""
        request = urllib.request.Request(self.browser.home + path, data=None if body is None else json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request, timeout=10) as answer:
                return answer.status, json.load(answer)
        except urllib.error.HTTPError as refused:
            return refused.code, json.load(refused)


def free_port() -> int:
    """A port of the loopback address that no program uses, as the system hands one out."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture(scope="module")
def app(request, tmp_path_factory):
    if not request.config.getoption("--browser"):
        pytest.skip("drives the web app in a headless browser; run with --browser")
    program = find_chrome()
    if program is None:
        pytest.skip("found no Chrome or Chromium; name the program in UE_ASSESS_CHROME")
    folder = tmp_path_factory.mktemp("webapp")
    settings_file, ids = build(folder)
    port = free_port()
    home = f"http://127.0.0.1:{port}/"
    log = folder / "server.log"
    with open(log, "w") as written:
        server = subprocess.Popen([sys.executable, "-m", "ue_assess", "serve", "--port", str(port)], stdout=written, stderr=written,
                                  env={**os.environ, "UE_ASSESS_SETTINGS": str(settings_file)})
    browser = None
    try:
        deadline = time.monotonic() + SERVER_S
        while True:
            assert server.poll() is None, f"the server did not start: {log.read_text().strip()}"
            try:
                with urllib.request.urlopen(home + "api/settings", timeout=1) as answer:
                    served = json.load(answer)
                break
            except OSError:
                assert time.monotonic() < deadline, "the server did not answer"
                time.sleep(0.2)
        # The port was free when the system handed it out, but another program may have taken it while the server
        # was starting; the tests would then take that program for the app.
        assert served.get("library_folder") == str(folder / "library"), f"port {port} was taken by another program"
        browser = Chrome(program, folder / "profile", home)
        yield App(browser, settings_file, ids)
    finally:
        if browser:
            browser.close()
        server.terminate()
        server.wait(10)


@pytest.fixture
def browser(app):
    """The browser, with no error and no display preference left over from an earlier test."""
    app.browser.errors.clear()
    app.browser.page("Storage.clearDataForOrigin", origin=app.browser.home.rstrip("/"), storageTypes="local_storage")
    yield app.browser
    assert app.browser.errors == []



# A recording's page, once its results are on screen. A tab is built when it is first shown: the checks are on the
# Overview tab, and the rows of the timeline on the Timeline tab.
RECORDING_READY = ".dash__lower .tabs__pane:not([hidden]) > *"
TIMELINE_READY = ".timeline__canvas"
# The text of each banner at the top of a recording's page, where the checks that ask for an answer are shown.
BANNERS = "[...document.querySelectorAll('.asks .banner')].map((b) => b.innerText)"
# The tabs offered under the timeline strip, and the one that is showing.
TABS = "[...document.querySelectorAll('.dash__lower [role=tab]')].filter((tab) => !tab.hidden).map((tab) => tab.textContent)"
SELECTED = "document.querySelector('.dash__lower [role=tab][aria-selected=true]').textContent"
RECORDING_TABS = {"overview": "Overview", "timeline": "Timeline", "measures": "Measures", "rom": "Range of motion",
                  "annotations": "Annotations"}
# The recording itself on its page, without the Assistant's report beside it, which is written from the same results.
RECORDING_PARTS = ".dash__header, .dash__notices, .dash__main"
# Whether the page is wider than the window, which it must never be.
SIDEWAYS = "document.documentElement.scrollWidth - document.documentElement.clientWidth"


def views(app: App) -> dict[str, tuple[str, str]]:
    """Every view tested here, by name: its route and what it shows once it is loaded. The patient's page with its
    comparison and note is tested in tests/test_webapp_patient.py."""
    return {
        "patients": ("#/", "main table"),
        **{f"recording, {label}": (app.recording("first", tab), RECORDING_READY) for tab, label in RECORDING_TABS.items()},
        "recording older than its review": (app.recording("changed"), RECORDING_READY),
        "recording not analyzed": (app.recording("waiting"), ".steps"),
        "settings": ("#/settings", ".settings__save"),
        "setup": ("#/setup", ".setup__models"),
    }


def set_value(browser: Chrome, selector: str, value: str, event: str = "input") -> None:
    """Put ``value`` in the box or list that matches ``selector`` and tell the page, as typing or choosing would."""
    browser.js(f"""(() => {{ const box = document.querySelector({json.dumps(selector)}); box.value = {json.dumps(value)};
        box.dispatchEvent(new Event({json.dumps(event)}, {{ bubbles: true }})); }})()""")


def press(browser: Chrome, key: str, shift: bool = False) -> None:
    """Press a key with nothing in focus that would take it."""
    browser.js(f"document.dispatchEvent(new KeyboardEvent('keydown', {{ key: {json.dumps(key)}, shiftKey: {json.dumps(shift)} }}))")
    browser.settle(0.2)


def on_paper(browser: Chrome, expression: str):
    """The value of a JavaScript expression while the page is laid out for printing."""
    browser.page("Emulation.setEmulatedMedia", media="print")
    try:
        return browser.js(expression)
    finally:
        browser.page("Emulation.setEmulatedMedia", media="")


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", WIDTHS)
def test_every_view_loads_without_a_script_error_and_never_scrolls_sideways(app, browser, width):
    for name, (route, ready) in views(app).items():
        browser.open(route, ready, width)
        assert browser.js(SIDEWAYS) == 0, name
        assert browser.errors == [], name


def test_a_recording_fits_a_wide_window_with_only_its_tabs_scrolling_and_scrolls_as_a_page_in_a_narrow_one(app, browser):
    fits = """(() => { const pane = document.querySelector('.dash__lower .tabs__pane:not([hidden])');
        return { inWindow: document.querySelector('.footer').getBoundingClientRect().bottom <= innerHeight,
                 pageScrolls: getComputedStyle(document.body).overflowY !== 'hidden' && document.documentElement.scrollHeight > innerHeight,
                 paneScrolls: pane.scrollHeight > pane.clientHeight }; })()"""
    browser.open(app.recording("first", "measures"), RECORDING_READY)
    assert browser.js(fits) == {"inWindow": True, "pageScrolls": False, "paneScrolls": True}
    # The videos, the score and the strip of the timeline stay in view above whichever tab is showing.
    assert browser.js("""['.pane--camera', '.score', '.transport', '.strip__canvas'].every((selector) => {
        const box = document.querySelector(selector).getBoundingClientRect(); return box.height > 0 && box.bottom <= innerHeight; })""")
    browser.open(app.recording("first", "measures"), RECORDING_READY, WIDTHS[0])
    assert browser.js(fits) == {"inWindow": False, "pageScrolls": True, "paneScrolls": False}


def test_the_videos_stand_side_by_side_with_the_most_room_and_nothing_beside_them_is_cut_off(app, browser):
    videos = "[...document.querySelectorAll('.pane--camera')].map((pane) => { const box = pane.getBoundingClientRect(); return [box.top, box.width]; })"
    # Each control of the 3D view and each part of the score card's column lies within the box that holds it.
    whole = """[['.pane--scene', '.pane--scene .pane__tools > *, .pane--scene .pane__label'], ['.dash__top', '.dash__side > *, .stage, .transport, .strip']]
        .every(([holder, parts]) => { const outer = document.querySelector(holder).getBoundingClientRect();
          return [...document.querySelectorAll(parts)].filter((part) => part.getClientRects().length).every((part) => {
            const box = part.getBoundingClientRect();
            return box.left >= outer.left - 1 && box.right <= outer.right + 1 && box.top >= outer.top - 1 && box.bottom <= outer.bottom + 1; }); })"""
    # The narrowest window that is one screen; a laptop with the Assistant open beside the recording; and without it.
    browser.open(app.recording("first", "overview"), RECORDING_READY, 1100)
    (top, width), (top_2, width_2) = browser.js(videos)
    assert top == top_2 and width == width_2 >= 360 and browser.js(whole)
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    without = browser.js(videos)[0][1]
    browser.wait_for("!document.querySelector('.dash__assistant-toggle').hidden")
    browser.click(".dash__assistant-toggle")
    browser.settle(0.5)
    try:
        (top, width), (top_2, width_2) = browser.js(videos)
        assert top == top_2 and without > width == width_2 >= 360 and browser.js(whole)
        # The 3D view is the smaller picture, under the score.
        scene, score = (browser.js(f"(() => {{ const box = document.querySelector('{part}').getBoundingClientRect(); return [box.top, box.width, box.left]; }})()")
                        for part in (".pane--scene", ".score"))
        assert scene[1] < width and scene[0] > score[0] and scene[2] == score[2]
    finally:
        browser.click(".dash__assistant button", "Close")


def test_the_tabs_follow_the_arrow_keys_and_the_address_and_the_last_one_is_remembered(app, browser):
    browser.open(app.recording("first", None), RECORDING_READY)
    # The Assistant has a panel of its own in a wide window.
    assert browser.js(TABS) == list(RECORDING_TABS.values()) and browser.js(SELECTED) == "Overview"
    time_shown = "document.querySelector('.transport__time').textContent"
    before = browser.js(time_shown)
    browser.js("""(() => { const tab = document.querySelector('.dash__lower [role=tab][aria-selected=true]'); tab.focus();
        tab.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight', bubbles: true })); })()""")
    # On the tabs the arrow moves between them, and does not step the video.
    assert browser.js(SELECTED) == "Timeline" and browser.js(time_shown) == before
    assert browser.js("document.activeElement.textContent") == "Timeline"
    browser.open(app.recording("first", None), RECORDING_READY)
    assert browser.js(SELECTED) == "Timeline"
    browser.open(app.recording("first", "rom"), RECORDING_READY)
    assert browser.js(SELECTED) == "Range of motion"
    # In a narrow window the Assistant's report and chat are tabs with the others.
    browser.open(app.recording("first", "overview"), RECORDING_READY, WIDTHS[0])
    assert browser.js(TABS) == [*RECORDING_TABS.values(), "Report", "Chat"]


def test_help_is_read_by_resting_the_pointer_and_nothing_waits_behind_a_what_this_is(app, browser):
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    for tab in RECORDING_TABS:
        browser.click(f".dash__lower [data-tab={tab}]")
    # Every tab has now been shown, and its text is in the page.
    assert "What this is" not in browser.js("document.querySelector('main').textContent")
    browser.click(".dash__lower [data-tab=overview]")
    assert browser.js("document.querySelectorAll('main details.reference, main details.explain').length") == 0
    (measure, *_) = [m for m in app.api(f"api/recordings/{PATIENT}/{app.ids['first']}")[1]["measures"] if m["headline"]]
    tip = "(() => { const box = document.getElementById('tip'); return box && !box.hidden && box.innerText; })()"
    assert not browser.js(tip)
    browser.js("""document.querySelector('.tile .term').dispatchEvent(new PointerEvent('pointerover', { bubbles: true, pointerType: 'mouse' }))""")
    assert measure["definition"] in browser.wait_for(tip)
    assert browser.js("document.querySelector('.tile .term').getAttribute('aria-describedby')") == "tip"
    press(browser, "Escape")
    assert not browser.js(tip)
    # What can be trusted how far is one hover away from the top of the page, with the checks one click away.
    browser.js("""document.querySelector('.trust-chip').dispatchEvent(new PointerEvent('pointerover', { bubbles: true, pointerType: 'mouse' }))""")
    assert "the worst of the score's own status and of the checks" in browser.wait_for(tip)
    # The keyboard's focus shows a tip at once. Focus that follows a press of the pointer does not, whatever the
    # browser makes of it: Safari takes a clicked list, and what a script focuses after it, for the keyboard's.
    browser.js("document.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, pointerType: 'mouse' }))")
    assert not browser.js(tip)
    browser.js("document.getElementById('review-test').focus()")
    assert browser.js("document.activeElement.id") == "review-test" and not browser.js(tip)
    browser.js("""(() => { document.activeElement.blur(); document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Tab', bubbles: true }));
        document.getElementById('review-test').focus(); })()""")
    assert "Which test the recording shows" in browser.js(tip)
    press(browser, "Escape")
    assert not browser.js(tip)


def test_the_video_plays_at_a_quarter_half_full_and_double_speed(app, browser):
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    speeds = "[...document.querySelectorAll('.transport .segmented__button')]"
    assert browser.js(f"{speeds}.map((b) => b.textContent)") == ["0.25×", "0.5×", "1×", "2×"]
    browser.click(".transport .segmented__button", "0.25×")
    assert browser.js(f"{speeds}.filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.textContent)") == ["0.25×"]
    # Each video then plays at about that speed; it is nudged a little to stay with the other.
    browser.click(".transport button", "Play")
    browser.wait_for("[...document.querySelectorAll('.stage video')].every((video) => video.playbackRate > 0.15 && video.playbackRate < 0.35)")


def test_an_event_that_is_not_counted_says_why(app, browser):
    browser.open(app.recording("first", "timeline"), TIMELINE_READY)
    assert browser.lines(".timeline__events-title") == ["Events (6)"]
    row = browser.js("""(() => { const row = [...document.querySelectorAll('.timeline__events tbody tr')]
        .find((tr) => tr.querySelector('th button').textContent.endsWith('not counted'));
        row.querySelector('th button').click(); return row.querySelector('th').innerText; })()""")
    assert row == "Peg put in, not counted\nBefore the start of the timed part"
    browser.settle(0.2)
    assert "Not counted in the score: before the start of the timed part." in browser.lines(".timeline__selected")
    # The events that count are numbered without those that do not.
    assert browser.js("[...document.querySelectorAll('.timeline__events tbody th button')].map((b) => b.textContent)") == [
        "Peg put in, not counted", "Peg put in 1", "Peg put in 2", "Peg put in, not counted", "Peg taken out 1", "Peg taken out 2"]


def test_the_timeline_plots_the_curves_chosen_and_reads_them_out_under_the_pointer(app, browser):
    browser.open(app.recording("first", "timeline"), TIMELINE_READY)
    series = app.api(f"api/recordings/{PATIENT}/{app.ids['first']}")[1]["curves"]["series"]
    pickers = "[...document.querySelectorAll('.timeline__picker select')]"
    # Every quantity the analysis kept against time can be chosen, under the group it belongs to.
    assert browser.js(f"[...{pickers}[0].querySelectorAll('optgroup')].map((group) => group.label)") == list(dict.fromkeys(s["group"] for s in series))
    assert browser.js(f"[...{pickers}[0].querySelectorAll('option')].map((option) => option.value).filter(Boolean)") == [s["key"] for s in series]
    assert browser.js(f"{pickers}.map((list) => list.value)") == ["wrist_speed", ""]
    set_value(browser, ".timeline__picker:nth-of-type(2) select", "opening", "change")
    chosen = browser.js(f"{pickers}.map((list) => list.selectedOptions[0].textContent)")
    assert len(chosen) == 2 and chosen[1].startswith(next(s["label"] for s in series if s["key"] == "opening"))
    # Under the pointer: the time, each curve's value there, and the nearest event.
    browser.js("""(() => { const canvas = document.querySelector('.timeline__canvas'); const box = canvas.getBoundingClientRect();
        canvas.dispatchEvent(new PointerEvent('pointermove', { clientX: box.left + box.width / 2, clientY: box.bottom - 40, bubbles: true })); })()""")
    readout = browser.wait_for("(() => { const tip = document.querySelector('.timeline .timeline__tooltip'); return !tip.hidden && tip.innerText; })()")
    lines = [line for line in readout.replace("\N{NO-BREAK SPACE}", " ").split("\n") if line]
    assert lines[0].endswith(" s") and lines[1].startswith(chosen[0].split(" (")[0]) and lines[2].startswith(chosen[1].split(" (")[0])
    assert lines[-1].startswith("Nearest event: Peg ")
    # Zoomed in, the way back to the whole recording is offered; and a kind of event can be left out.
    zoom = "[...document.querySelectorAll('.timeline__toolbar button')].map((b) => b.textContent)"
    assert "Whole recording" not in browser.js(zoom)
    browser.click(".timeline__toolbar button[aria-label='Zoom in']")
    assert "Whole recording" in browser.js(zoom)
    browser.click(".timeline__toolbar button", "Whole recording")
    assert "Whole recording" not in browser.js(zoom)
    chips = "Object.fromEntries([...document.querySelectorAll('.timeline__toolbar .chip')].map((chip) => [chip.textContent, chip.getAttribute('aria-pressed')]))"
    assert browser.js(chips) == {"Peg put in": "true", "Peg taken out": "true", "Cycles": "true"}
    browser.click(".timeline__toolbar .chip", "Peg taken out")
    assert browser.js(chips)["Peg taken out"] == "false"


def test_a_recording_without_curves_of_its_own_still_plots_the_speed_of_the_hand(app, browser):
    browser.open(app.recording("first", "timeline"), TIMELINE_READY)
    curves = browser.js(f"""(async () => {{
        const real = window.fetch;
        window.fetch = async (url, options) => {{
            const answer = await real(url, options);
            if (new URL(url, location.href).pathname !== '/api/recordings/{PATIENT}/{app.ids["first"]}') return answer;
            const result = await answer.json();
            result.curves = {{ speed: {{ t0: 0, dt: 0.1, values: [0.1, null, 0.3] }} }};
            return new Response(JSON.stringify(result), {{ headers: {{ 'Content-Type': 'application/json' }} }});
        }};
        const {{ loadRecording }} = await import('/js/recording/model.js');
        const model = await loadRecording('{PATIENT}', '{app.ids["first"]}');
        window.fetch = real;
        return model.curves.map((curve) => [curve.key, curve.unit, [...curve.values].map((value) => Number.isNaN(value) ? null : Math.round(value * 10))]);
    }})()""")
    assert curves == [["wrist_speed", "m/s", [1, None, 3]]]


def test_every_measure_is_listed_by_group_with_its_definition_a_hover_away(app, browser):
    browser.open(app.recording("first", "measures"), RECORDING_READY)
    measures = app.api(f"api/recordings/{PATIENT}/{app.ids['first']}")[1]["measures"]
    assert browser.js("[...document.querySelectorAll('.measures__group h3')].map((h) => h.textContent)") == list(dict.fromkeys(m["group"] for m in measures))
    shown = "[...document.querySelectorAll('.measures tr[data-measure]')].filter((row) => !row.hidden).map((row) => row.dataset.measure)"
    # The lowest, highest and range of each joint are measures too (three a joint). They are not listed here a second
    # time: one line represents them and links to the tab that shows them joint by joint.
    of_joints = [m for m in measures if m["group"] == "Range of motion"]
    joints = app.api(f"api/recordings/{PATIENT}/{app.ids['first']}")[1]["rom"]["joints"]
    assert len(of_joints) == 3 * len(joints) > 0
    assert sorted(browser.js(shown)) == sorted(m["key"] for m in measures if m not in of_joints)
    pointer = "[...document.querySelectorAll('.measures__group')].find((group) => group.querySelector('h3').textContent === 'Range of motion')"
    assert browser.js(f"[...{pointer}.querySelectorAll('tr')].map((row) => row.innerText.replace(/\\s+/g, ' '))") == [
        f"Lowest, highest and range of {len(joints)} joint angles On the Range of motion tab"]
    browser.js(f"{pointer}.querySelector('button').click()")
    assert browser.js(SELECTED) == "Range of motion"
    browser.click(".dash__lower [role=tab]", "Measures")
    # No definition takes room on the page: it is the hover help of the measure's name.
    peak = next(m for m in measures if m["key"] == "peak_speed")
    assert peak["definition"] not in browser.js("document.querySelector('.measures').innerText")
    browser.js("""document.querySelector('tr[data-measure=peak_speed] .term').dispatchEvent(new PointerEvent('pointerover', { bubbles: true, pointerType: 'mouse' }))""")
    assert peak["definition"] in browser.wait_for("(() => { const box = document.getElementById('tip'); return box && !box.hidden && box.innerText; })()")
    set_value(browser, ".measures__find", "smoothness")
    assert browser.js(shown) == [m["key"] for m in measures if "smoothness" in f"{m['label']} {m['group']}".lower()] != []
    # A measure pointed to from elsewhere is shown on this tab and picked out.
    browser.open(f"{app.recording('first', None)}?measure=peak_speed", RECORDING_READY)
    assert browser.js(SELECTED) == "Measures"
    assert browser.js("[...document.querySelectorAll('tr.is-highlighted')].map((row) => row.dataset.measure)") == ["peak_speed"]
    # Bringing the row into view scrolls its tab and nothing else: the page is one screen, with its top bar in place.
    assert browser.js("[document.scrollingElement.scrollTop, document.querySelector('.topbar').getBoundingClientRect().top]") == [0, 0]
    assert browser.js("document.documentElement.scrollHeight <= innerHeight")
    # One of a joint's measures, or the joint itself, is its row on the Range of motion tab.
    for key in (of_joints[0]["key"], joints[0]["key"]):
        browser.open(f"{app.recording('first', None)}?measure={key}", RECORDING_READY)
        assert browser.js(SELECTED) == "Range of motion"
        assert browser.js("[...document.querySelectorAll('tr.is-highlighted')].map((row) => row.dataset.joint)") == [joints[0]["key"]]


def test_the_range_of_motion_gives_each_joint_with_its_status_and_plots_its_angle_on_the_timeline(app, browser):
    browser.open(app.recording("first", "rom"), RECORDING_READY)
    joints = app.api(f"api/recordings/{PATIENT}/{app.ids['first']}")[1]["rom"]["joints"]
    rows = browser.js("""Object.fromEntries([...document.querySelectorAll('.rom__table tbody tr')].map((row) => [row.dataset.joint,
        { name: row.querySelector('th').innerText, status: row.querySelector('.status, [class*=status--]')?.innerText ?? row.cells[6].innerText,
          numbers: [...row.querySelectorAll('.rom__number')].map((cell) => cell.innerText.replace(/[^0-9.\\u2212-]/g, '')), plot: !!row.querySelector('.rom__plot') }]))""")
    assert list(rows) == [joint["key"] for joint in joints] and len(joints) > 0
    known = next(joint for joint in joints if joint["min"] is not None)
    unknown = next(joint for joint in joints if joint["min"] is None)
    number = lambda value: f"{value:g}".replace("-", "\N{MINUS SIGN}")  # noqa: E731
    assert rows[known["key"]]["name"] == known["label"]
    assert rows[known["key"]]["numbers"] == [number(known[key]) for key in ("min", "max", "range", "typical")]
    assert known["status"] in rows[known["key"]]["status"] and rows[known["key"]]["plot"]
    # A joint whose angle could not be worked out says so, and offers no number.
    assert "not available" in rows[unknown["key"]]["status"] and rows[unknown["key"]]["numbers"] == [""] * 4
    browser.click(f"tr[data-joint={known['key']}] .rom__plot")
    assert browser.js(SELECTED) == "Timeline"
    assert browser.js("document.querySelector('.timeline__picker select').value") == known["series"]
    # A result from before the joints were measured says so plainly.
    said = browser.js("""(async () => { const { createMeasures } = await import('/js/recording/measures.js');
        const measures = createMeasures({ onPlot: () => {}, onRom: () => {} });
        measures.update({ result: { measures: [{ key: 'a', label: 'A', group: 'G', value: { value: 1, unit: 's', status: 'measured', reasons: [] } }] }, curves: [] });
        return measures.rom.innerText; })()""")
    assert said.startswith("This recording has no range-of-motion results.")


def test_an_attempt_says_who_made_it_only_when_that_was_another_person(app, browser):
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    # A number and its unit are kept together by a no-break space.
    assert [line.replace("\N{NO-BREAK SPACE}", " ") for line in browser.lines(".attempts")] == [
        "3 attempts at the test in this recording",
        "0.0 s to 0.1 s, by another person", "Test completed · 1 placed, 1 taken out", "Score this one",
        "0.2 s to 0.3 s", "Stopped early · 1 placed", "Score this one",
        "0.4 s to 1.8 s", "Test completed · 2 placed, 2 taken out", "Scored"]


# The lists of the quality panel as they are shown: whether quiet, and the text of each label's entry.
PANEL = """[...document.querySelectorAll('#quality ul.checks')].map((list) => ({
    quiet: list.classList.contains('checks--quiet'), items: [...list.children].filter((li) => li.checkVisibility()).map((li) => li.innerText)}))"""


def test_the_checks_tell_notes_from_remarks_and_show_what_asks_for_an_answer_at_the_top(app, browser):
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    counted, quiet = browser.js(PANEL)
    # The note affects the score and the remark does not.
    assert not counted["quiet"] and any(item.startswith("Test") and NOTE in item for item in counted["items"])
    assert quiet["quiet"] and any(item.startswith("Test") and REMARK in item for item in quiet["items"])
    assert REMARK not in "".join(counted["items"]) and NOTE not in "".join(quiet["items"])
    assert browser.lines("#quality h3") == ["Not counted in Overall"]
    # The checks to make in the video bear on the score as the note does; another person's hand at work in the timed
    # part asks for a look at what it did, and does not bear on the score.
    items = app.api(f"api/recordings/{PATIENT}/{app.ids['first']}")[1]["quality"]["items"]
    (other,) = [item for item in items if item["key"] == "other_hands"]
    assert {item["text"]: item["affects_score"] for item in items if item["asks"]} == {**dict.fromkeys(CHECKS, True), other["text"]: False}
    # Whatever asks for an answer is shown at the top of the page: what affects the score first, the requests under
    # one label together. The panel does not show it again.
    assert browser.js(BANNERS) == ["Test\n" + "\n".join(CHECKS), f"Other hands: {other['text']}"]
    assert not any(text in "".join(counted["items"] + quiet["items"]) for text in (*CHECKS, other["text"]))
    assert not any(item.startswith("Other hands") for item in quiet["items"])
    # Nor does the score card repeat a reason that a check already states, for the score or for a count, while the check asks.
    assert browser.js("[...document.querySelectorAll('.score .score__value li')].map((li) => li.textContent)") == ["No start signal is recorded."]
    counts = browser.js("document.querySelector('.score .score__counts').textContent")
    assert WHY not in counts and BOTH in counts
    # The chip at the top of the page shows Overall, and opens the checks.
    assert browser.lines(".trust-chip") == ["Trust: ≈ estimated"] or "estimated" in "".join(browser.lines(".trust-chip"))
    browser.open(app.recording("first", "timeline"), TIMELINE_READY)
    browser.click(".trust-chip")
    assert browser.js(SELECTED) == "Overview" and browser.js("document.activeElement.id") == "quality"


def test_an_unreliable_value_whose_reason_a_check_says_again_points_to_the_check(app, browser):
    # Shown on one line with an unreliable or unavailable value, its first reason is what makes it so. Where a check
    # at the top of the page says that reason again, a pointer to the check takes its place, not the next reason.
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    left = browser.js(f"""(async () => {{
        const {{ unsaid, WITH_THE_REQUEST }} = await import('/js/recording/scorecard.js');
        const asking = [{{ text: {json.dumps(CHECKS[0])} }}];
        const reasons = (value, status, given) => unsaid({{ value, unit: 's', status, reasons: given }}, asking).reasons;
        return [WITH_THE_REQUEST, reasons(9.1, 'unreliable', [{json.dumps(WHY)}, 'One camera.']),
                reasons(null, 'unavailable', [{json.dumps(WHY)}]), reasons(9.1, 'estimated', [{json.dumps(WHY)}, 'One camera.']),
                reasons(9.1, 'unreliable', ['Too few.', {json.dumps(WHY)}]), reasons(9.1, 'unreliable', ['Too few.'])];
    }})()""")
    pointer = left.pop(0)
    assert left == [[pointer, "One camera."], [pointer], ["One camera."], ["Too few."], ["Too few."]]


def test_a_printed_recording_is_one_sheet_with_a_note_heading_only_with_a_note_and_each_check_once(app, browser):
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    result = app.api(f"api/recordings/{PATIENT}/{app.ids['first']}")[1]
    asking = [item["text"] for item in result["quality"]["items"] if item["asks"]]
    printed = """[...document.querySelectorAll('.sheet__notes :is(h2, li, p)')]
        .filter((e) => e.getClientRects().length > 0 && e.innerText.trim()).map((e) => e.innerText)"""
    # Each request, and the reason the first one says again, as often as the page shows it and whether the panel does.
    # The Assistant's report, beside the recording on screen, is written from the same results and is left out.
    shown = lambda page, panel: f"""[...{json.dumps(asking)}, {json.dumps(WHY)}].map((text) => [
        [...document.querySelectorAll('{page}')].map((part) => part.innerText).join('\\n').split(text).length - 1,
        document.querySelector('{panel}').innerText.includes(text)])"""  # noqa: E731
    # On screen each is shown once, at the top, and not again in the panel.
    assert browser.js(shown(RECORDING_PARTS, "#quality")) == [[1, False]] * 4
    # The note is typed on the Annotations tab.
    browser.click(".dash__lower [data-tab=annotations]")
    browser.page("Emulation.setEmulatedMedia", media="print")
    try:
        without = browser.js(printed)
        # On paper each is shown once too, with the checks, because the top is not printed.
        asked = browser.js(shown("body", ".sheet__trust"))
        headings = browser.js("[...document.querySelectorAll('.sheet h2')].filter((h) => h.getClientRects().length > 0).map((h) => h.innerText)")
        sheet = browser.js("document.body.innerText")
        # With a note typed, the heading comes back. The box is emptied again before the page is left, which would store it.
        set_value(browser, "#note", "Tired by the end.")
        noted = browser.js(printed)
        set_value(browser, "#note", "")
    finally:
        browser.page("Emulation.setEmulatedMedia", media="")
    assert without[0] == "Your marks" and "regrasp" in without[1] and "Note" not in without
    assert len(asking) == 3 and asked == [[1, True]] * 4
    assert noted[:2] == ["Note", "Tired by the end."]
    # One recording on the sheet: its score, its measures, its range of motion and the checks; none of the controls.
    assert headings == ["Time to complete", "Measures", "Range of motion", "How far to trust this recording", "Your marks"]
    assert f"Dexterity test results: {PATIENT}" in sheet and "Time to complete" in sheet
    assert all(measure["label"] in sheet for measure in result["measures"] if measure["group"] != "Range of motion")
    assert all(joint["label"] in sheet for joint in result["rom"]["joints"])
    assert not any(control in sheet for control in ("Play", "Mark this moment", "Keyboard marking", "Find a measure"))


def test_marks_are_moments_or_spans_with_a_kind_made_by_button_or_key_and_can_be_exported(app, browser):
    recording = f"api/recordings/{PATIENT}/{app.ids['second']}"
    browser.open(app.recording("second", "annotations"), RECORDING_READY)
    rows = """[...document.querySelectorAll('.marks__row')].map((row) => [row.querySelector('.marks__time').textContent.replace(/\\u00a0/g, ' '),
        row.querySelector('.marks__kind').value, row.querySelector('.marks__label').value])"""
    saved = "document.querySelector('.dash__saved').innerText.startsWith('Saved at')"

    def stored() -> list[dict]:
        """The marks the server holds, once the page has saved what it shows."""
        browser.wait_for(saved)
        browser.settle(0.3)
        return [{key: value for key, value in mark.items() if value not in (None, "")} for mark in app.api(recording)[1]["review"]["marks"]]

    try:
        # A span from the playhead to its position a second later.
        browser.click(".annotations button", "Start a span")
        press(browser, "ArrowRight", shift=True)
        browser.click(".annotations button", "End the span")
        (span,) = stored()
        assert span["t_end"] == pytest.approx(span["t"] + 1.0, abs=0.05) and "kind" not in span
        # Its kind and its words are typed in place.
        set_value(browser, ".marks__row .marks__kind", "Rest", "change")
        set_value(browser, ".marks__row .marks__label", "paused", "change")
        assert stored() == [{**span, "kind": "Rest", "label": "paused"}]
        # In the keyboard marking mode a key marks the moment with its kind, and Z takes the newest mark back.
        press(browser, "2")
        assert len(browser.js(rows)) == 1
        browser.click(".annotations .chip", "Keyboard marking")
        assert [line for line in browser.lines(".markkeys") if len(line) > 1][1:6] == ["Drop", "Compensation", "Tremor", "Rest", "Other"]
        press(browser, "2")
        assert [row[1] for row in browser.js(rows)] == ["Rest", "Compensation"] or sorted(row[1] for row in browser.js(rows)) == ["Compensation", "Rest"]
        assert {mark.get("kind") for mark in stored()} == {"Rest", "Compensation"}
        assert all("t_end" not in mark for mark in stored() if mark["kind"] == "Compensation")
        press(browser, "z")
        assert [row[1] for row in browser.js(rows)] == ["Rest"] and stored() == [{**span, "kind": "Rest", "label": "paused"}]
        # With the mode off the keys mark nothing.
        browser.click(".annotations .chip", "Keyboard marking")
        press(browser, "2")
        assert len(browser.js(rows)) == 1
        # The marks and the events can be taken out as a file, in two forms.
        browser.wait_for("!document.querySelector('.annotations__exports').hidden")
        assert browser.js("[...document.querySelectorAll('.annotations__exports a')].map((a) => new URL(a.href).pathname)") == [
            f"/{recording}/marks.json", f"/{recording}/marks.csv"]
        assert app.api(f"{recording}/marks.json")[0] == 200
        # The note for the recording and leaving it out of comparisons are kept here too.
        assert browser.js("[!!document.querySelector('.annotations #note'), !!document.querySelector('.annotations__exclude input')]") == [True, True]
    finally:
        # Left as it was found, for the tests that follow.
        while browser.js("document.querySelectorAll('.marks__row').length"):
            browser.click(".marks__row button[aria-label^='Delete']")
        assert stored() == []


def test_the_size_of_the_text_is_chosen_at_the_top_and_remembered(app, browser):
    browser.open("#/", "main table")
    size = "getComputedStyle(document.documentElement).fontSize"
    pressed = "[...document.querySelectorAll('#text-size button')].map((b) => b.getAttribute('aria-pressed'))"
    assert browser.js(size) == "15px" and browser.js(pressed) == ["false", "true", "false"]
    browser.click("#text-size button:last-child")
    assert browser.js(size) == "17px" and browser.js(pressed) == ["false", "false", "true"]
    for width in WIDTHS:
        browser.open(app.recording("first", "overview"), RECORDING_READY, width)
        assert browser.js(size) == "17px" and browser.js(SIDEWAYS) == 0


def test_the_first_page_opens_with_a_guide_that_one_button_closes_and_brings_back(app, browser):
    guide = "(() => { const g = document.querySelector('.welcome'); return [!g.hidden, g.querySelectorAll('.welcome__test').length, g.querySelectorAll('.welcome__step').length]; })()"
    button = "(() => { const b = [...document.querySelectorAll('.page__actions button')].find((b) => /guide/.test(b.textContent)); return [b.textContent, b.getAttribute('aria-expanded')]; })()"
    for width in WIDTHS:
        browser.open("#/", "main table", width)
        assert browser.js(guide) == [True, 3, 4] and browser.js(button) == ["Close the guide", "true"]
        assert browser.js(SIDEWAYS) == 0
    browser.click(".page__actions button", "Close the guide")
    assert browser.js(guide)[0] is False and browser.js(button) == ["Show the guide", "false"]
    # The choice is remembered, and the same button brings the guide back.
    browser.open("#/", "main table")
    assert browser.js(guide)[0] is False
    browser.click(".page__actions button", "Show the guide")
    assert browser.js(guide)[0] is True and browser.js(button) == ["Close the guide", "true"]


def test_the_assistant_stands_beside_a_wide_recording_and_can_be_closed(app, browser):
    panel = "document.querySelector('.dash__assistant').getBoundingClientRect().width"
    lower = "[...document.querySelectorAll('.dash__lower > [role=tablist] [role=tab]')].filter((tab) => !tab.hidden).map((tab) => tab.textContent)"
    toggle = "document.querySelector('.dash__assistant-toggle')"
    # In a very wide window it starts open, with its two tabs; the recording's own tabs do not repeat them.
    browser.open(app.recording("first", "overview"), RECORDING_READY, 1600)
    browser.wait_for(f"{panel} > 0")
    assert browser.js("[...document.querySelectorAll('.dash__assistant [role=tab]')].map((tab) => tab.textContent)") == ["Report", "Chat"]
    assert browser.js(lower) == ["Overview", "Timeline", "Measures", "Range of motion", "Annotations"]
    main = browser.js("document.querySelector('.dash__main').getBoundingClientRect().width")
    browser.click(".dash__assistant button", "Close")
    assert browser.js(panel) == 0 and browser.js("document.querySelector('.dash__main').getBoundingClientRect().width") > main
    # It stays closed until it is asked for again, one click away.
    browser.open(app.recording("first", "overview"), RECORDING_READY, 1600)
    browser.wait_for(f"!{toggle}.hidden")
    assert browser.js(panel) == 0 and browser.js(f"{toggle}.getAttribute('aria-pressed')") == "false"
    browser.click(".dash__assistant-toggle")
    assert browser.js(panel) > 0 and browser.js(f"{toggle}.getAttribute('aria-pressed')") == "true"
    browser.js("localStorage.clear()")
    # On a laptop it starts closed, so that the videos keep their room.
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    browser.wait_for(f"!{toggle}.hidden")
    assert browser.js(panel) == 0
    # In a window with no room for it at the side, its report and chat are tabs with the others.
    browser.open(app.recording("first", "overview"), RECORDING_READY, 1100)
    browser.wait_for(f"{lower}.length === 7")
    assert browser.js(lower)[-2:] == ["Report", "Chat"] and browser.js(f"{toggle}.hidden") and browser.js(panel) == 0


def test_a_result_older_than_its_review_says_so_and_is_refused_in_the_servers_words(app, browser):
    browser.open(app.recording("changed", "overview"), RECORDING_READY)
    assert browser.lines("div[role=status] .banner") == ["These results were computed before the latest change to the test, hand, trial "
                                                          "times or penalties. Read the test again"]
    status, refusal = app.api("api/compare", {"patient": PATIENT, "recordings": [app.ids["first"], app.ids["changed"]]})
    assert status == 409 and refusal["detail"] == ("The results of the recording of Mar 16, 2026, 10:00 AM were computed before the latest "
                                                   "change to its test, hand, trial times or penalties; have the test read again.")


def test_a_refused_setting_shows_the_servers_sentence_and_nothing_is_saved(app, browser):
    stored = app.settings_file.read_text()
    browser.open("#/settings", ".settings__save")
    set_value(browser, "#models-folder", "models")
    browser.click(".settings__save button[type=submit]")
    shown = browser.wait_for("document.querySelector('.banner--problem:not([hidden])')?.innerText")
    expected = settings_problems(Settings(**{**json.loads(stored), "models_folder": "models"}))
    assert shown == "Not saved. " + " ".join(expected) and "full path" in shown
    assert app.settings_file.read_text() == stored


def test_the_3d_view_stands_beside_the_videos_turned_to_the_patients_side_and_can_be_hidden(app, browser):
    browser.open(app.recording("first", "overview"), RECORDING_READY)
    # No switch between the videos and the 3D view: both show.
    showing = "[...document.querySelectorAll('.pane--camera, .pane--scene')].map((e) => e.getBoundingClientRect().width > 0)"
    assert browser.js(showing) == [True, True, True] and browser.js("document.querySelectorAll('[data-mode]').length") == 0
    views = "[...document.querySelector('.pane--scene select').options]"
    assert browser.js(f"{views}.filter((option) => !option.hidden).map((option) => option.textContent)") == [
        "From above", "From the patient's side", f"From camera {FRONT}", "From camera window"]
    assert browser.js("document.querySelector('.pane--scene select').value") == "patient"
    # The patient's fingers point at 165 degrees in the table frame (synthetic.OPEN): the patient sits behind them, at -15.
    side = browser.js(f"""(async () => {{
        const {{ loadRecording }} = await import('./js/recording/model.js');
        const {{ patientSide }} = await import('./js/recording/scene3d.js');
        const side = patientSide(await loadRecording('{PATIENT}', '{app.ids["first"]}'), [0, 0, 0]);
        return [side.azimuth * 180 / Math.PI, side.from]; }})()""")
    assert side[0] == pytest.approx(-15.0, abs=2.0) and side[1] == "hand"
    # Turned by hand, the list says so until a view is chosen again.
    browser.js("""(() => { const canvas = document.querySelector('.pane--scene canvas');
        for (const [type, x] of [['pointerdown', 100], ['pointermove', 160], ['pointerup', 160]])
          canvas.dispatchEvent(new PointerEvent(type, { clientX: x, clientY: 100, pointerId: 1, bubbles: true })); })()""")
    assert browser.js("document.querySelector('.pane--scene select').selectedOptions[0].textContent") == "Turned by hand"
    # It is the small picture until it is made the large one, with the videos small beside it; and back.
    width = lambda part: browser.js(f"document.querySelector('{part}').getBoundingClientRect().width")  # noqa: E731
    video = width(".pane--camera")
    assert width(".pane--scene") < video
    browser.click(".pane--scene button", "Larger")
    browser.settle(0.5)
    assert width(".pane--scene") > width(".pane--camera") < video
    browser.click(".pane--scene button", "Smaller")
    browser.settle(0.5)
    assert width(".pane--scene") < width(".pane--camera") == video
    # It cannot be hidden: nothing takes it off the screen, not even a choice stored by an earlier version.
    assert not browser.js("[...document.querySelectorAll('.pane--scene button')].some((b) => b.textContent === 'Hide')")
    assert browser.js("document.querySelector('.options input[data-key=scene3d]') === null")


def test_the_settings_page_chooses_a_reference_camera_and_names_cameras_and_tells_how_an_earlier_file_was_read(app, browser):
    stored = app.settings_file.read_text()
    try:
        browser.open("#/settings", ".settings__save")
        assert browser.js("[...document.querySelector('#reference-camera').options].map((option) => option.value)") == ["", FRONT, SIDE]
        assert browser.js(f"document.querySelector('#name-{SIDE}').value") == "window"
        browser.js(f"""(() => {{ const box = document.querySelector('#name-{FRONT}'); box.value = ' door ';
            box.dispatchEvent(new Event('input')); const choice = document.querySelector('#reference-camera'); choice.value = '{SIDE}';
            choice.dispatchEvent(new Event('change')); }})()""")
        browser.click(".settings__save button[type=submit]")
        browser.wait_for("document.querySelector('.settings__save')?.innerText.includes('Settings saved')")
        saved = json.loads(app.settings_file.read_text())
        assert saved["camera_names"] == {FRONT: "door", SIDE: "window"} and saved["reference_camera"] == SIDE
        # A file an earlier version wrote, which labels both cameras as the front camera.
        old = {key: value for key, value in json.loads(stored).items() if key not in ("reference_camera", "camera_names")}
        app.settings_file.write_text(json.dumps({**old, "camera_roles": {SIDE: "front", FRONT: "front"}}))
        browser.open("#/settings", ".settings__save")
        assert browser.js("document.querySelector('#reference-camera').value") == FRONT
        assert any(f"Camera {FRONT}, whose serial number sorts first" in line for line in browser.lines("form"))
    finally:
        app.settings_file.write_text(stored)


def test_without_the_model_files_the_list_and_the_set_up_page_say_so_and_a_copy_refused_shows_why(app, browser, tmp_path):
    # The models folder of the app built here is empty.
    browser.open("#/", "main table")
    banner = browser.wait_for("document.querySelector('main .banner')?.innerText")
    assert banner.startswith("The hand model files are not on this computer yet")
    browser.click("main .banner a")
    browser.wait_for("!!document.querySelector('.setup__models')")
    assert browser.lines(".setup__models") == ["3 files are still missing."]
    assert browser.js("[...document.querySelectorAll('main button')].map((b) => b.textContent)")[:2] == [
        "Download the model files (67 MB)", "Copy from this folder"]
    # Run by `python -m ue_assess serve`, not by the installed app: no Quit button, and nothing said about quitting.
    assert browser.js("document.getElementById('quit').hidden") is True
    assert "Quitting the app" not in browser.lines("main")
    browser.js(f"""(() => {{ const box = document.querySelector('#models-source'); box.value = {json.dumps(str(tmp_path / 'stick'))};
        box.dispatchEvent(new Event('input')); }})()""")
    browser.click("button", "Copy from this folder")
    shown = browser.wait_for("document.querySelector('.banner--problem:not([hidden])')?.innerText")
    assert shown.startswith("Not copied. ") and "plug it in" in shown


def test_while_the_model_files_are_copied_the_set_up_page_says_so_and_its_buttons_wait(app, browser, tmp_path):
    browser.open("#/setup", ".setup__models")
    # The server's answer to the copy is held back, as from a slow USB stick, until the test lets it through.
    browser.js("""(() => { const real = window.fetch; window.letCopyThrough = null;
        window.fetch = (url, options) => String(url).includes('/api/models/copy')
          ? new Promise((resolve) => { window.letCopyThrough = () => resolve(real(url, options)); }) : real(url, options); })()""")
    browser.js(f"""(() => {{ const box = document.querySelector('#models-source'); box.value = {json.dumps(str(tmp_path / 'stick'))};
        box.dispatchEvent(new Event('input')); }})()""")
    browser.click("button", "Copy from this folder")
    browser.wait_for("window.letCopyThrough !== null")
    buttons = "Object.fromEntries([...document.querySelectorAll('main button')].map((b) => [b.textContent, b.disabled]))"
    assert browser.js(buttons) == {"Download the model files (67 MB)": True, "Copy from this folder": True}
    assert "Copying and checking the files…" in browser.lines(".setup")
    browser.js("window.letCopyThrough()")
    shown = browser.wait_for("document.querySelector('.banner--problem:not([hidden])')?.innerText")
    assert shown.startswith("Not copied. ") and "plug it in" in shown
    assert browser.js(buttons) == {"Download the model files (67 MB)": False, "Copy from this folder": False}
    assert "Copying and checking the files…" not in browser.lines(".setup")



# Replaces the server inside the page where the order of its answers about one recording matters: the queue, as
# `stand.queue` sets it; saving the review, answered as stored with no analysis queued; and the result, with the checks
# of `stand.quality` once set, or of `stand.hold` for the next answer only, which then waits for `stand.release()`.
STAND_IN = """(patient, recording) => {
    const real = window.fetch;
    const own = `/api/recordings/${encodeURIComponent(patient)}/${encodeURIComponent(recording)}`;
    const answer = (body) => new Response(JSON.stringify(body), {headers: {'Content-Type': 'application/json'}});
    window.stand = {jobs: {running: null, queued: [], recent: []}, quality: null, hold: null, release: null,
        queue: async (running) => {
            stand.jobs = running ? {running: {patient, recording, step: 'task', progress: 0}, queued: [], recent: []}
                : {running: null, queued: [], recent: [{patient, recording, ok: true, message: ''}]};
            (await import('/js/jobs.js')).refreshJobs();
        }};
    window.fetch = async (url, options = {}) => {
        const {pathname} = new URL(url, location.href);
        if (pathname === '/api/jobs') return answer(stand.jobs);
        if (pathname === `${own}/review`) return answer({saved: true, review: JSON.parse(options.body), analysis_queued: false});
        if (pathname !== own) return real(url, options);
        const result = await (await real(url, options)).json();
        const held = stand.hold;
        stand.hold = null;
        result.quality = held ?? stand.quality ?? result.quality;
        return held ? new Promise((resolve) => { stand.release = () => resolve(answer(result)); }) : answer(result);
    };
}"""


def test_the_requests_at_the_top_follow_the_latest_change_whatever_order_the_answers_come_in(app, browser):
    browser.open(app.recording("first"), RECORDING_READY)
    shown = browser.js(BANNERS)
    browser.js(f"({STAND_IN})({json.dumps(PATIENT)}, {json.dumps(app.ids['first'])})")
    replaced, latest = "A request of results that have since been replaced.", "A request as it stands after the latest change."
    asking = {text: {"overall": "estimated", "items": [{"key": "task_check", "label": "Test", "status": "estimated", "text": text,
                                                        "affects_score": True, "asks": True}]} for text in (replaced, latest)}
    status = "document.querySelector('div[role=status] .banner')"

    def choose(hand: str) -> None:
        browser.js(f"""(() => {{ const list = document.querySelector('#review-hand'); list.value = '{hand}';
            list.dispatchEvent(new Event('change')); }})()""")

    def analyzed_again() -> None:
        """The queue reports the recording being analyzed and then done; the page then loads the new results."""
        browser.js("stand.queue(true)")
        browser.wait_for(f"!!{status}")
        browser.js("stand.queue(false)")

    # The checks read after a change come back only once new results are on screen: they are older, and dropped.
    browser.js(f"stand.hold = {json.dumps(asking[replaced])}")
    choose("left")
    browser.wait_for("!!stand.release")
    analyzed_again()
    browser.wait_for(f"!{status}")
    browser.js("stand.release()")
    browser.settle()
    assert browser.js(BANNERS) == shown
    # A change saved while new results are loading is answered after them: the checks are read again.
    browser.js(f"stand.release = null; stand.hold = {json.dumps(asking[replaced])}; stand.quality = {json.dumps(asking[latest])}")
    analyzed_again()
    browser.wait_for("!!stand.release")
    choose("right")
    browser.wait_for(f"({BANNERS})[0] === {json.dumps(f'Test: {latest}')}")
    browser.js("stand.release()")
    browser.wait_for(f"!{status}")
    browser.wait_for(f"({BANNERS}).join() === {json.dumps(f'Test: {latest}')}")


def test_only_a_change_of_the_test_or_the_hand_reads_the_checks_again(app, browser):
    browser.open(app.recording("first"), RECORDING_READY)
    shown = browser.js(BANNERS)
    browser.js(f"({STAND_IN})({json.dumps(PATIENT)}, {json.dumps(app.ids['first'])})")
    newer = {"overall": "estimated", "items": [{"key": "task_check", "label": "Test", "status": "estimated", "text": "A newer request.",
                                                "affects_score": True, "asks": True}]}
    browser.js(f"stand.quality = {json.dumps(newer)}")
    saved = "document.querySelector('.fact--saved').innerText"
    # A start of the trial set at the playhead is saved, and the checks are not read for it.
    browser.js("document.dispatchEvent(new KeyboardEvent('keydown', {key: '['}))")
    browser.wait_for(f"{saved}.startsWith('Saved at')")
    browser.settle(0.5)
    assert browser.js(BANNERS) == shown
    # A hand chosen may answer a request, and they are.
    browser.js("""(() => { const list = document.querySelector('#review-hand'); list.value = 'left';
        list.dispatchEvent(new Event('change')); })()""")
    browser.wait_for(f"({BANNERS}).join() === 'Test: A newer request.'")


def test_where_only_requests_at_the_top_set_overall_the_panel_says_so_on_screen(app, browser):
    browser.open(app.recording("first"), RECORDING_READY)
    panel, said = "document.querySelector('#quality').innerText", "Set by what the top of the page asks you to check."
    # The note, which the panel shows, is as bad as Overall.
    assert said not in browser.js(panel)
    browser.js(f"({STAND_IN})({json.dumps(PATIENT)}, {json.dumps(app.ids['first'])})")
    table = ("The flat surface taken for the table is not one the hand worked on, so it may be a wall or the floor. "
             "Check that the cameras see the table top.")
    other = "1 event in the timed part was made by another person's hand and is not counted. Please check in the video whether another hand helped."
    asking = {"overall": "unreliable", "items": [
        {"key": "table", "label": "Table", "status": "unreliable", "text": table, "affects_score": True, "asks": True},
        {"key": "task_note", "label": "Test", "status": "estimated", "text": NOTE, "affects_score": True, "asks": False},
        {"key": "other_hands", "label": "Other hands", "status": "estimated", "text": other, "affects_score": False, "asks": True}]}
    browser.js(f"stand.quality = {json.dumps(asking)}")
    browser.js("""(() => { const list = document.querySelector('#review-hand'); list.value = 'left';
        list.dispatchEvent(new Event('change')); })()""")
    browser.wait_for(f"({BANNERS}).join() === {json.dumps(f'Table: {table},Other hands: {other}')}")
    # Only the request at the top is as bad as Overall: the panel says where it is, and shows the note. Nothing it
    # shows is left out of Overall, so it has no heading for that.
    shown = browser.js(panel)
    assert said in shown and NOTE in shown and not any(text in shown for text in (table, other, "Not counted in Overall"))
    # On paper the checks are printed with the requests themselves.
    printed = on_paper(browser, "document.querySelector('.sheet__trust').innerText")
    assert all(text in printed for text in (table, other, "Not counted in Overall")) and said not in printed


def test_a_request_answered_by_a_choice_leaves_the_top_at_once_and_stays_in_the_panel_as_a_fact(app, browser):
    # Late, as the server then reads that recording's test again, with the real reader.
    browser.open(app.recording("second"), RECORDING_READY)
    items = app.api(f"api/recordings/{PATIENT}/{app.ids['second']}")[1]["quality"]["items"]
    (confirm,) = [item["text"] for item in items if item["key"] == "task" and item["asks"]]
    fact = "The folder name says BBT but the video looks like 9HPT."
    assert confirm == f"{fact} Please confirm which test this is."
    asked = "\n".join(["Test", confirm, *CHECKS])
    panel = "document.querySelector('#quality ul.checks').innerText"
    assert browser.js(BANNERS)[0] == asked and fact not in browser.js(panel)
    browser.js("""(() => { const list = document.querySelector('#review-test'); list.value = '9HPT';
        list.dispatchEvent(new Event('change')); })()""")
    # The request goes as soon as the choice is saved. Until the test has been read again with it, the item stays in
    # the panel, without asking and without the request.
    shown = browser.wait_for(f"""(() => {{ const top = ({BANNERS})[0]; const panel = {panel};
        return top !== {json.dumps(asked)} && [top, panel.includes({json.dumps(fact)}), panel.includes('Please confirm')]; }})()""")
    assert shown == ["\n".join(["Test", *CHECKS]), True, False]


def test_reading_the_test_again_from_the_banner_queues_it_and_a_reading_without_a_test_says_why_once(app, browser):
    # Last, as the server then reads that recording's test with the real reader, which finds no apparatus in it.
    browser.open(app.recording("changed"), RECORDING_READY)
    browser.click("div[role=status] .banner button", "Read the test again")

    def queued() -> set[str]:
        jobs = app.api("api/jobs")[1]
        return {job["recording"] for job in [*jobs["queued"], *jobs["recent"], *filter(None, [jobs["running"]])]}

    deadline = time.monotonic() + PAGE_S
    while app.ids["changed"] not in queued():
        assert time.monotonic() < deadline, "the recording was not queued"
        time.sleep(0.1)
    # Without a test there is no score. Why is said once, with the checks, on screen and on paper, and what to check
    # is shown at the top. Only the list of tests says that no test was recognized.
    deadline = time.monotonic() + SERVER_S
    while (read := app.api(f"api/recordings/{PATIENT}/{app.ids['changed']}")[1])["state"] != "ready" or (read.get("task") or {}).get("task"):
        assert time.monotonic() < deadline, "the test was not read again"
        time.sleep(0.2)
    (why,), (asked,) = read["task"]["notes"], read["task"]["checks"]
    browser.open(app.recording("changed"), RECORDING_READY)
    shown = lambda page, panel: (f"[[...document.querySelectorAll('{page}')].map((part) => part.innerText).join('\\n')"  # noqa: E731
                                 f".split({json.dumps(why)}).length - 1, "
                                 f"document.querySelector('{panel}').innerText.includes({json.dumps(why)})]")
    assert browser.js(shown(RECORDING_PARTS, "#quality")) == [1, True] and browser.js(BANNERS) == [f"Test: {asked}"]
    assert browser.js("[document.querySelector('#review-test').selectedOptions[0].text, "
                      "document.querySelector('#review-test').parentElement.querySelector('.fact__source')]") == ["Not recognized", None]
    assert on_paper(browser, shown("body", ".sheet__trust")) == [1, True]



# ---------------------------------------------------------------------------
# One of each id, the chat panel, the tables beside the Assistant, the room of the timeline
# ---------------------------------------------------------------------------

# Ids that more than one element of the page carries, with how many carry each.
TWICE = """Object.fromEntries(Object.entries([...document.querySelectorAll('[id]')].reduce((seen, element) =>
    ({ ...seen, [element.id]: (seen[element.id] ?? 0) + 1 }), {})).filter(([, count]) => count > 1))"""


def window(browser: Chrome, width: int, height: int) -> None:
    """Give the window another size without loading the page again."""
    browser.page("Emulation.setDeviceMetricsOverride", width=width, height=height, deviceScaleFactor=1, mobile=False)
    browser.settle(0.4)


def open_assistant(browser: Chrome, tab: str) -> None:
    """Open the Assistant at the side of a recording, on one of its two tabs."""
    browser.wait_for("!document.querySelector('.dash__assistant-toggle').hidden")
    if browser.js("document.querySelector('.dash__assistant').hidden"):
        browser.click(".dash__assistant-toggle")
    browser.click(".dash__assistant [role=tab]", tab)


@pytest.mark.parametrize("width", (390, 1100, 1440, 1600))
def test_no_page_has_two_elements_with_the_same_id(app, browser, width):
    for name, (route, ready) in views(app).items():
        browser.open(route, ready, width)
        assert browser.js(TWICE) == {}, name
    # A recording with every tab shown once, and the Assistant in each place it can appear: its report and its chat are
    # moved between the side and the tabs, never built twice.
    browser.open(app.recording("first", "overview"), RECORDING_READY, width)
    if width >= 1360:
        open_assistant(browser, "Chat")
        open_assistant(browser, "Report")
    browser.wait_for("document.querySelectorAll('#assistant-format').length > 0")
    for tab in browser.js(TABS):
        browser.click(".dash__lower > [role=tablist] [role=tab]", tab)
        assert browser.js(TWICE) == {}, tab
    window(browser, 1100 if width >= 1360 else 1440, 900)
    assert browser.js(TWICE) == {}
    assert browser.js("['#assistant-format', '#assistant-question'].map((id) => document.querySelectorAll(id).length)") == [1, 1]


def test_the_chat_beside_a_recording_keeps_the_newest_turn_and_the_question_box_in_view(app, browser):
    for question in ("What was the time to complete?", "What limits trust in this recording?", "How did the timed part go?",
                     "Which values are estimated or unreliable?", "What was the time to complete?"):
        assert app.api("api/chat", {"patient": PATIENT, "recordings": [app.ids["first"]], "question": question})[0] == 200
    try:
        browser.open(app.recording("first", "overview"), RECORDING_READY)
        open_assistant(browser, "Chat")
        turns = "[...document.querySelectorAll('.assistant-chat__turn')]"
        browser.wait_for(f"{turns}.length === 10")
        browser.settle(0.4)
        box = "(selector) => document.querySelector(selector).getBoundingClientRect()"
        thread = "document.querySelector('.assistant-chat__thread')"
        within = f"((turn) => {{ const [a, b] = [turn.getBoundingClientRect(), {thread}.getBoundingClientRect()]; return a.bottom > b.top + 20 && a.top < b.bottom - 20; }})"
        # The conversation is the one part of the panel that scrolls, and it has more than fits.
        assert browser.js("""[...document.querySelectorAll('.dash__assistant, .dash__assistant *')].filter((e) => e.scrollHeight > e.clientHeight + 1
            && ['auto', 'scroll'].includes(getComputedStyle(e).overflowY)).map((e) => e.className)""") == ["assistant-chat__thread"]
        # The newest turn is in view; so are Clear above the conversation, and the question box with its one-line notice under it.
        assert browser.js(f"{within}({turns}.pop())")
        edges = lambda selector: browser.js(f"(() => {{ const r = ({box})({json.dumps(selector)}); return [r.top, r.bottom]; }})()")  # noqa: E731
        panel, conversation = edges(".dash__assistant"), edges(".assistant-chat__thread")
        for part in (".assistant-chat__clear", ".assistant-chat__form", ".assistant-chat__notice"):
            top, bottom = edges(part)
            assert panel[0] <= top < bottom <= panel[1] <= 900, part
        assert edges(".assistant-chat__clear")[1] <= conversation[0] and edges(".assistant-chat__form")[0] >= conversation[1]
        notice = "document.querySelector('.assistant-chat__notice')"
        assert browser.js(f"{notice}.getBoundingClientRect().height < 2 * parseFloat(getComputedStyle({notice}).fontSize)")
        assert browser.js(f"{notice}.innerText") == "Stays on this computer. Leave names out."
        # Scrolled up to an earlier turn, the conversation stays there when the panel is drawn again.
        browser.js(f"{thread}.scrollTop = 0")
        browser.settle(0.2)
        browser.click(".dash__assistant [role=tab]", "Report")
        browser.click(".dash__assistant [role=tab]", "Chat")
        browser.settle(0.3)
        assert browser.js(f"{thread}.scrollTop") == 0
        # A new question goes to the end; so does the panel when it is closed and opened again.
        browser.js("""(() => { const box = document.querySelector('#assistant-question'); box.value = 'What was the time to complete?';
            box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true })); })()""")
        browser.wait_for(f"{turns}.length === 12 && !document.querySelector('.assistant-chat__turn--waiting')")
        browser.settle(0.3)
        assert browser.js(f"{within}({turns}.pop())") and browser.js(f"{thread}.scrollTop") > 0
        browser.click(".dash__assistant button", "Close")
        browser.click(".dash__assistant-toggle")
        browser.settle(0.4)
        assert browser.js(f"{within}({turns}.pop())")
    finally:
        request = urllib.request.Request(f"{browser.home}api/patients/{PATIENT}/chat", method="DELETE")
        urllib.request.urlopen(request, timeout=10).close()


def test_the_range_of_motion_fits_beside_the_assistant_without_scrolling_sideways(app, browser):
    browser.open(app.recording("first", "rom"), RECORDING_READY)
    wide = browser.js("[...document.querySelectorAll('.rom__table thead th')].filter((th) => th.offsetParent).map((th) => th.innerText.split(' (')[0])")
    assert "Typical" in wide
    open_assistant(browser, "Report")
    browser.settle(0.4)
    scroll = "document.querySelector('.rom .table-scroll')"
    assert browser.js(f"{scroll}.scrollWidth - {scroll}.clientWidth") == 0
    # The hidden columns are covered elsewhere in the row: the typical angle on the bar, the status by the mark at each number.
    shown = browser.js("[...document.querySelectorAll('.rom__table thead th')].filter((th) => th.offsetParent).map((th) => th.innerText.split(' (')[0])")
    assert "Typical" not in shown and shown[0] == "Joint" and shown[-1] == "Over time"
    assert "typical" in browser.js("document.querySelector('.rom__bar').getAttribute('aria-label')")
    plot = "document.querySelector('.rom__plot').getBoundingClientRect()"
    assert browser.js(f"{plot}.width > 20 && {plot}.right <= {scroll}.getBoundingClientRect().right + 1")
    browser.click(".rom__plot")
    assert browser.js(SELECTED) == "Timeline"


@pytest.mark.parametrize("width, height", [(1440, 900), (1280, 800)])
def test_the_timeline_shows_its_rows_and_a_curve_together_and_the_divider_shares_out_the_height(app, browser, width, height):
    browser.open(app.recording("first", "overview"), RECORDING_READY, width)
    window(browser, width, height)
    top = "document.querySelector('.dash__top').getBoundingClientRect().height"
    on_overview = browser.js(top)
    browser.click(".dash__lower > [role=tablist] [role=tab]", "Timeline")
    browser.wait_for("!!document.querySelector('.timeline__canvas')")
    if height < 900:
        # The banners that ask for an answer take height from the page until they are answered. The smaller window
        # is measured as it is once they are answered; the banners are not part of the timeline.
        browser.js("document.querySelector('.dash__notices').hidden = true")
    browser.settle(0.5)
    # The timeline takes height from the videos while it shows, and its rows with the curve end inside its tab.
    assert browser.js(top) < on_overview
    pane = "document.querySelector('.dash__lower > .tabs__pane:not([hidden])').getBoundingClientRect()"
    canvas = "document.querySelector('.timeline__canvas').getBoundingClientRect()"
    assert browser.js("document.querySelector('.timeline__picker select').value") == "wrist_speed"
    assert browser.js(f"{canvas}.bottom <= {pane}.bottom && {canvas}.top >= {pane}.top"), browser.js(
        f"[{canvas}.top, {canvas}.bottom, {pane}.top, {pane}.bottom, {top}, [...document.querySelectorAll('.timeline__label')].map((l) => l.textContent + l.offsetHeight), "
        "document.querySelector('.dash__notices').offsetHeight, document.querySelector('.dash__header').offsetHeight]")
    assert browser.js(f"{pane}.bottom") <= height
    assert browser.js("document.querySelector('.timeline__toolbar').getBoundingClientRect().height") < 40
    # The rows switched on once and left are in a small menu of the toolbar.
    assert browser.js("[...document.querySelectorAll('.timeline__rows .chip')].map((chip) => chip.textContent)")[:1] == ["Cycles"]
    # The divider is dragged to give the videos more height; that is remembered, and a double click restores the default.
    fitted = browser.js(top)
    at = browser.js("(() => { const r = document.querySelector('.dash__divider').getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; })()")
    for kind, y in (("mousePressed", at[1]), ("mouseMoved", at[1] + 60), ("mouseReleased", at[1] + 60)):
        browser.page("Input.dispatchMouseEvent", type=kind, x=at[0], y=y, button="left", buttons=1, clickCount=1)
    browser.settle(0.4)
    dragged = browser.js(top)
    assert 40 <= dragged - fitted <= 80
    assert isinstance(browser.js("JSON.parse(localStorage.getItem('ue-assess.display')).topShare"), float)
    browser.open(app.recording("first", "timeline"), TIMELINE_READY, width)
    if height < 900:
        browser.js("document.querySelector('.dash__notices').hidden = true")
    window(browser, width, height)
    assert abs(browser.js(top) - dragged) <= 2
    browser.js("document.querySelector('.dash__divider').dispatchEvent(new MouseEvent('dblclick', { bubbles: true }))")
    browser.settle(0.4)
    assert abs(browser.js(top) - fitted) <= 2 and browser.js("JSON.parse(localStorage.getItem('ue-assess.display')).topShare") is None
