"""The patient page in a real browser: its tabs, the scope they share, the report and the chat.

Opt-in like tests/test_webapp.py, and built on its harness: ``python -m pytest --browser tests/test_webapp_patient.py``.
The app is served from a results folder built here out of synthetic recordings of one patient over several
visit days: two tests, both hands, a day with two attempts, a score that is unreliable and a recording that is
not analyzed. The language model is a small program started here on this computer that answers as the model
program would, so the report and the chat can be tested without a real model.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request
from dataclasses import asdict
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from synthetic import NO_QUIRKS, OPEN, SIDE, WORK_CENTER, Hand, detect, sway, write_recording
from test_webapp import PAGE_S, SERVER_S, WIDTHS, Chrome, find_chrome, free_port
from ue_assess import pipeline, tasks
from ue_assess.config import Settings
from ue_assess.io.data_folders import scan_data_folders
from ue_assess.model import ESTIMATED, MEASURED, UNRELIABLE, Event, TaskResult, Trial, Value
from ue_assess.workspace import Workspace

PATIENT = "V1"
MODEL = "stand-in:1b"
REVIEWER = "A. Clinician"
WEAK = "The pegs were hidden by the hand for most of the timed part."

# The recordings, by name: when, the test its folder is named for, the hand that did it, and the score the stand-in
# reading finds with its status; None for the one that is left unanalyzed. The Nine-Hole Peg Test with the right hand
# is the series recorded last, twice on its first day.
VISITS = {
    "peg_right_1": (datetime(2026, 3, 2, 10, 0), "9HPT", "right", 1.50, ESTIMATED),
    "peg_right_1b": (datetime(2026, 3, 2, 10, 20), "9HPT", "right", 1.44, ESTIMATED),
    "peg_left_1": (datetime(2026, 3, 2, 10, 40), "9HPT", "left", 1.62, ESTIMATED),
    "blocks_right_1": (datetime(2026, 3, 16, 9, 30), "BBT", "right", 3.0, MEASURED),
    "peg_right_2": (datetime(2026, 3, 16, 9, 45), "9HPT", "right", 1.38, UNRELIABLE),
    "blocks_right_2": (datetime(2026, 3, 30, 14, 0), "BBT", "right", 4.0, MEASURED),
    "peg_left_2": (datetime(2026, 3, 30, 14, 15), "9HPT", "left", 1.55, ESTIMATED),
    "peg_right_3": (datetime(2026, 3, 30, 14, 30), "9HPT", "right", 1.30, MEASURED),
    "peg_right_4": (datetime(2026, 4, 13, 11, 0), "9HPT", "right", 1.21, ESTIMATED),
    "peg_left_waiting": (datetime(2026, 4, 13, 11, 20), "9HPT", "left", None, None),
}
SERIES = ("peg_right_1", "peg_right_1b", "peg_right_2", "peg_right_3", "peg_right_4")


def hands(side: str) -> tuple[Hand, ...]:
    """The hand that does the test, alone in view; each visit moves a little differently, so the measures differ."""
    return (Hand(side, sway(WORK_CENTER, (0.12, 0.10, 0.05), 3.0), **OPEN),)


def identify(scene, skeleton, hint, chosen):
    """The test is the one the folder is named for."""
    test = chosen or hint
    return test, {"score": 1.0}, {"clinician": chosen, "folder_hint": hint, "detected": test, "scores": {test: 1.0},
                                  "source": "clinician" if chosen else "detected"}


def reading(test: str, side: str, score: float, status: str):
    """A reading of the test that finds one attempt with the given score: a time to complete for the Nine-Hole Peg
    Test, a number of blocks for the Box and Blocks Test."""
    def analyze(task, scene, skeleton, apparatus, review, rules):
        def event(kind, t, site):
            return Event(kind, t, t - 0.05, t + 0.05, site=site, confidence="confirmed", hand=side, evidence={})
        start = 0.3
        end = start + (score if test == "9HPT" else 1.5)
        reasons = [] if status == MEASURED else [WEAK] if status == UNRELIABLE else ["No start signal is recorded."]
        if test == "9HPT":
            events = [event("insert", 0.5, 0), event("insert", 0.8, 1), event("remove", 1.0, 0), event("remove", end - 0.1, 1)]
            label, outcome = "Time to complete", Value(score, "s", status, reasons)
            counts = {"pegs_placed": Value(2.0, "pegs", MEASURED, []), "pegs_removed": Value(2.0, "pegs", MEASURED, [])}
        else:
            events = [event("transfer", 0.5 + 0.3 * n, 1) for n in range(int(score))]
            label, outcome = "Blocks in 60 seconds", Value(score, "blocks", status, reasons)
            counts = {}
        return TaskResult(
            task=test, apparatus={}, events=events,
            trial=Trial(start, end, (start - 0.05, start + 0.05), (end - 0.05, end + 0.05), status="completed", progress="done"),
            outcome_label=label, outcome=outcome, counts=counts, working_hand=side,
            working_hand_index=next((i for i, hand in enumerate(skeleton.hands) if hand.side == side), None))
    return analyze


def build_visits(folder: Path, model_address: str = "") -> tuple[Path, dict[str, str]]:
    """Write the recordings of VISITS and analyze all but the one that waits; return the settings file and each
    recording's id by its name."""
    data, library = folder / "data", folder / "library"
    truths = {name: write_recording(data / PATIENT / test / f"recording_{day:%Y%m%d_%H%M%S}", hands(side), frames=120, scale=0.5,
                                    quirks=NO_QUIRKS, epoch_ms=day.timestamp() * 1000.0)
              for name, (day, test, side, _, _) in VISITS.items()}
    settings = Settings(data_folders=[str(data)], library_folder=str(library), models_folder=str(folder / "models"),
                        camera_names={SIDE: "window"}, reviewer=REVIEWER, ollama_url=model_address or "http://localhost:11434",
                        ollama_model=MODEL if model_address else "")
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
        for name, (_, test, side, score, status) in VISITS.items():
            if score is None:
                continue
            patch.setitem(pipeline.STEP_FUNCTIONS, "hands", detected(truths[name]))
            patch.setitem(pipeline.STEP_FUNCTIONS, "calibration", calibrated(truths[name]))
            patch.setattr(tasks, "analyze", reading(test, side, score, status))
            pipeline.process_recording(entries[truths[name].folder.name], settings)
    # One recording is left out of comparisons, and one has a note and a mark.
    Workspace.for_recording(library, PATIENT, ids["peg_right_1b"]).save_review({"excluded": True})
    Workspace.for_recording(library, PATIENT, ids["peg_right_3"]).save_review({"note": "Tired by the end.", "marks": [{"t": 1.0, "label": "regrasp"}]})
    return settings_file, ids


# ---------------------------------------------------------------------------
# The language model, replaced by a program on this computer
# ---------------------------------------------------------------------------


def stand_in_reply(body: dict) -> dict:
    """What the stand-in model returns for a request of the app: text taken word for word from what it was given,
    which is what the app's checks let through."""
    said = body["messages"][-1]["content"]
    lines = [line.removeprefix("- ").strip() for line in said.splitlines()]
    wanted = body["format"]["properties"]
    if "answer" in wanted:
        # The first fact that states a value of one recording.
        reply = {"answer": next(line for line in lines if re.search(r" in recording [A-Z]+: \d", line))}
    elif "assessment" in wanted:
        looks = [line for line in lines if line.startswith(("Look at", "Check", "Record"))]
        reply = {"assessment": next(line for line in lines if " shows the " in line), "plan": looks[:1]}
    else:
        # A line to reword under each id: returned as it is.
        reply = {key: line.split(": ", 1)[1] for line in lines for key in wanted if line.startswith(f"{key}: ")}
    read = sum(len(message["content"]) for message in body["messages"]) // 5
    return {"message": {"role": "assistant", "content": json.dumps(reply)}, "done_reason": "stop", "prompt_eval_count": read, "eval_count": 30}


@pytest.fixture(scope="module")
def model():
    """The address of a program on this computer that answers as the language model program does; ``asked`` on the
    fixture's server lists the requests it was sent."""
    class Answers(BaseHTTPRequestHandler):
        def do_GET(self):
            sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.path == "/api/tags":
                reply = {"models": [{"name": MODEL}]}
            else:
                body = json.loads(sent)
                self.server.asked.append(body)
                reply = stand_in_reply(body)
            reply = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(reply)))
            self.end_headers()
            self.wfile.write(reply)
        do_POST = do_GET

        def log_message(self, *args):
            pass

    try:
        server = HTTPServer(("127.0.0.1", 0), Answers)
    except OSError:
        pytest.skip("no server can be started on this computer")
    server.asked = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


# ---------------------------------------------------------------------------
# The app
# ---------------------------------------------------------------------------


class Visits:
    """The app with the patient of VISITS: the browser, each recording's id by its name, and the server's API."""

    def __init__(self, browser: Chrome, ids: dict[str, str], model, library: Path) -> None:
        self.browser, self.ids, self.model, self.library = browser, ids, model, library

    def api(self, path: str):
        with urllib.request.urlopen(self.browser.home + path, timeout=10) as answer:
            return json.load(answer)

    def page(self, tab: str, *names: str) -> str:
        chosen = f"&ids={','.join(self.ids[name] for name in names)}" if names else ""
        return f"#/patient/{PATIENT}?tab={tab}{chosen}"


@pytest.fixture(scope="module")
def visits(request, tmp_path_factory, model):
    if not request.config.getoption("--browser"):
        pytest.skip("drives the web app in a headless browser; run with --browser")
    program = find_chrome()
    if program is None:
        pytest.skip("found no Chrome or Chromium; name the program in UE_ASSESS_CHROME")
    folder = tmp_path_factory.mktemp("patient")
    settings_file, ids = build_visits(folder, f"http://127.0.0.1:{model.server_port}")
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
        assert served.get("library_folder") == str(folder / "library"), f"port {port} was taken by another program"
        browser = Chrome(program, folder / "profile", home)
        yield Visits(browser, ids, model, folder / "library")
    finally:
        if browser:
            browser.close()
        server.terminate()
        server.wait(10)


@pytest.fixture
def browser(visits):
    """The browser, with no error left over from an earlier test, and none allowed in this one."""
    visits.browser.errors.clear()
    yield visits.browser
    assert visits.browser.errors == []


TABS = {"recordings": ".recordings", "overview": ".visits", "trends": ".trend", "compare": ".compare__table",
        "report": ".assistant-report__paper", "chat": ".assistant-chat__suggestion"}
SCOPE = "document.querySelector('.patient__scope').innerText.replace(/\\s+/g, ' ').trim()"
SELECTED_TAB = "document.querySelector('[role=tab][aria-selected=true]').textContent"
DEFAULT_SCOPE = "SCOPE Nine-Hole Peg Test, right hand · 5 recordings · Mar 2, 2026 to Apr 13, 2026 most recent"
# The texts of the cells of one row of the overview, by the row's name and hand.
CELLS = """(name, about) => [...[...document.querySelectorAll('.visits tbody tr')].find((tr) =>
    tr.querySelector('th').innerText.startsWith(name) && tr.querySelector('.visits__about').textContent.startsWith(about))
    .querySelectorAll('.visits__cell')]"""
READOUT = "document.querySelector('.trend--score .trend__readout').innerText.split('\\n').filter(Boolean)"


def point_at(browser: Chrome, card: str, place: int, count: int) -> None:
    """Move the pointer to one recording of a trend chart: the points stand evenly between the chart's edges (EDGE in trends.js)."""
    browser.js(f"""(async () => {{ const {{ EDGE }} = await import('/js/patient/trends.js');
        const canvas = document.querySelector({json.dumps(card)} + ' canvas'); const box = canvas.getBoundingClientRect();
        const x = box.left + EDGE + {place} * (box.width - 2 * EDGE) / {count - 1};
        canvas.dispatchEvent(new PointerEvent('pointermove', {{ clientX: x, clientY: box.top + 20, bubbles: true }})); }})()""")
    browser.settle(0.1)


def wait_text(browser: Chrome, selector: str, text: str) -> None:
    browser.wait_for(f"(document.querySelector({json.dumps(selector)})?.innerText ?? '').includes({json.dumps(text)})")


# ---------------------------------------------------------------------------
# The tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", WIDTHS)
def test_every_tab_loads_without_a_script_error_and_never_scrolls_sideways(visits, browser, width):
    browser.open("#/", "main table", width)
    assert browser.js("document.documentElement.scrollWidth - document.documentElement.clientWidth") == 0
    for tab, ready in TABS.items():
        browser.open(visits.page(tab), ready, width)
        assert browser.js("document.documentElement.scrollWidth - document.documentElement.clientWidth") == 0, tab
        assert browser.errors == [], tab
    # With recordings of two tests in scope, and with the list of measures open.
    browser.open(visits.page("compare", "peg_right_1", "peg_right_4", "blocks_right_1", "blocks_right_2"), ".compare__table", width)
    browser.click(".picker summary")
    assert browser.js("document.documentElement.scrollWidth - document.documentElement.clientWidth") == 0
    assert browser.js("(() => { const box = document.querySelector('.picker__list').getBoundingClientRect(); return box.left >= 0 && box.right <= innerWidth; })()")


def test_the_page_is_six_tabs_and_the_address_keeps_the_tab(visits, browser):
    browser.open(f"#/patient/{PATIENT}", "[role=tablist]")
    assert browser.js("[...document.querySelectorAll('[role=tab]')].map((tab) => tab.textContent)") == [
        "Recordings", "Overview", "Trends", "Compare", "Report", "Chat"]
    # Every tab says what it is for when the pointer rests on it.
    assert browser.js("[...document.querySelectorAll('[role=tab]')].every((tab) => tab.dataset.tip.length > 20)")
    browser.click("[role=tab]", "Trends")
    browser.wait_for("!!document.querySelector('.trend')")
    assert browser.js("location.hash") == f"#/patient/{PATIENT}?tab=trends"
    # No explanation waits behind a "What this is": explanations are tips.
    for tab, ready in TABS.items():
        browser.open(visits.page(tab), ready)
        assert "What this is" not in browser.js("document.querySelector('main').innerText"), tab
        assert browser.js("document.querySelectorAll('main details.disclosure').length") == 0, tab


def test_the_addresses_of_the_earlier_compare_and_note_pages_open_their_tabs(visits, browser):
    chosen = f"{visits.ids['peg_right_1']},{visits.ids['peg_right_4']}"
    browser.open(f"#/patient/{PATIENT}/compare?ids={chosen}", ".compare__table")
    assert browser.js("location.hash") == f"#/patient/{PATIENT}?tab=compare&ids={chosen}"
    assert browser.js(SELECTED_TAB) == "Compare"
    assert browser.js("document.querySelectorAll('.compare__table thead th a').length") == 2
    browser.open(f"#/patient/{PATIENT}/note?ids={chosen}", ".assistant-report__paper")
    assert browser.js("location.hash") == f"#/patient/{PATIENT}?tab=report&ids={chosen}"
    assert browser.js(SELECTED_TAB) == "Report"
    assert "from 2 recordings" in browser.js("document.querySelector('.assistant-report__meta').innerText")


def test_one_scope_is_shared_by_the_tabs_and_starts_with_the_series_recorded_last(visits, browser):
    browser.open(visits.page("recordings"), ".recordings")
    assert browser.js(SCOPE) == DEFAULT_SCOPE
    first, last = visits.ids["peg_left_1"], visits.ids["peg_left_2"]
    browser.click(f".recordings tbody tr:has(a[href$='{first}']) input")
    assert browser.js(SCOPE) == "SCOPE Nine-Hole Peg Test, left hand · 1 recording · Mar 2, 2026, 10:40 AM Clear"
    assert browser.js("location.hash") == f"#/patient/{PATIENT}?tab=recordings&ids={first}"
    # The overview shows the same selection and adds to it.
    browser.click("[role=tab]", "Overview")
    pressed = f"({CELLS})('Nine-Hole Peg Test', 'Left hand').map((cell) => cell.getAttribute('aria-pressed'))"
    assert browser.js(pressed) == ["true", "false"]
    browser.js(f"({CELLS})('Nine-Hole Peg Test', 'Left hand')[1].click()")
    assert browser.js(pressed) == ["true", "true"]
    assert browser.js(SCOPE) == "SCOPE Nine-Hole Peg Test, left hand · 2 recordings · Mar 2, 2026 to Mar 30, 2026 Clear"
    # Compare, the report and the chat are about those two.
    browser.click("[role=tab]", "Compare")
    browser.wait_for("document.querySelectorAll('.compare__table thead th a').length === 2")
    assert browser.lines(".compare__head h2") == ["Nine-Hole Peg Test, left hand"]
    browser.click("[role=tab]", "Report")
    wait_text(browser, ".assistant-report__meta", "from 2 recordings")
    # The selection is in the address, so a reload keeps it; Clear goes back to the series recorded last.
    browser.open(visits.page("recordings", "peg_left_1", "peg_left_2"), ".recordings")
    assert browser.js(f"[...document.querySelectorAll('.recordings tbody input:checked')].length") == 2
    browser.click(".patient__scope button", "Clear")
    assert browser.js(SCOPE) == DEFAULT_SCOPE
    assert browser.js("document.querySelectorAll('.recordings tbody input:checked').length") == 0
    assert last not in browser.js("location.hash")


def test_the_overview_shows_each_score_with_its_status_and_opens_a_recording(visits, browser):
    browser.open(visits.page("overview"), ".visits")
    assert browser.js("[...document.querySelectorAll('.visits thead th')].map((th) => th.innerText)") == [
        "Test and hand", "Mar 2, 2026", "Mar 16, 2026", "Mar 30, 2026", "Apr 13, 2026"]
    # The days are above their columns: the table's head must not be laid out beside its body.
    assert browser.js("""(() => { const left = (css) => Math.round(document.querySelector(css).getBoundingClientRect().left);
        return left('.visits thead th:nth-child(2)') === left('.visits tbody td:nth-child(2)'); })()""") is True
    cells = f"({CELLS})('Nine-Hole Peg Test', 'Right hand')"
    assert browser.js(f"{cells}.map((cell) => cell.innerText.replace(/\\s+/g, ''))") == ["≈1.5", "≈1.44", "!1.38", "1.3", "≈1.21"]
    assert browser.js(f"{cells}.map((cell) => cell.className.split('visits__cell--')[1].split(' ')[0])") == [
        "estimated", "estimated", "unreliable", "measured", "estimated"]
    assert browser.js(f"({CELLS})('Box and Blocks Test', 'Right hand').map((cell) => cell.innerText.trim())") == ["3", "4"]
    # A recording that is not analyzed says so, cannot be put in scope, and can still be opened.
    waiting = "document.querySelector('.visits__cell--pending')"
    assert browser.js(f"[{waiting}.innerText, {waiting}.getAttribute('aria-disabled')]") == ["Not analyzed yet", "true"]
    browser.js(f"{waiting}.click()")
    assert browser.js(SCOPE) == DEFAULT_SCOPE
    # The tip of a cell shows the day, the test and hand, the score and why it is not simply measured.
    said = browser.js(f"""(async () => {{ const cell = {cells}[2]; cell.focus();
        cell.dispatchEvent(new PointerEvent('pointerdown', {{ pointerType: 'touch', bubbles: true }}));
        return document.querySelector('#tip').innerText; }})()""")
    assert "March 16, 2026" in said and "Nine-Hole Peg Test, right hand" in said and WEAK in said
    # The name of a row puts all of its recordings in scope.
    browser.click(".visits__group", "Box and Blocks Test")
    assert browser.js(SCOPE) == "SCOPE Box and Blocks Test, right hand · 2 recordings · Mar 16, 2026 to Mar 30, 2026 Clear"
    # A double click opens the recording, and so does Enter.
    browser.js(f"{cells}[3].dispatchEvent(new MouseEvent('dblclick', {{ bubbles: true }}))")
    browser.wait_for(f"location.hash.endsWith('/recording/{visits.ids['peg_right_3']}')")
    browser.open(visits.page("overview"), ".visits")
    browser.js(f"{cells}[0].dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', bubbles: true, cancelable: true }}))")
    browser.wait_for(f"location.hash.endsWith('/recording/{visits.ids['peg_right_1']}')")


def test_a_trend_reads_out_the_recording_pointed_at_with_its_change_from_the_first_and_the_previous(visits, browser):
    browser.open(visits.page("trends"), ".trend--score canvas")
    assert browser.lines(".trends__head h2") == ["Nine-Hole Peg Test, right hand"]
    assert browser.lines(".trend--score .trend__title") == ["Time to complete (s)"]
    assert browser.lines(".trend--score .trend__direction") == ["A lower value is the better performance."]
    read = lambda: [line.replace("\N{NO-BREAK SPACE}", " ") for line in browser.js(READOUT)]  # noqa: E731
    latest = read()
    assert latest[0] == "Apr 13, 2026, 11:00 AM · latest" and "1.21" in "".join(latest)
    assert latest[-2:] == ["Since first: −0.29 s (−19.3%)", "Since previous: −0.09 s (−6.9%)"]
    point_at(browser, ".trend--score", 0, 5)
    assert read()[0] == "Mar 2, 2026, 10:00 AM" and read()[-1] == "Starting point"
    point_at(browser, ".trend--score", 1, 5)
    assert read()[-1] == "Left out of comparisons"
    # An unreliable score is shown and not compared; the next one is counted from the first, which is also the one before it.
    point_at(browser, ".trend--score", 2, 5)
    assert "unreliable" in "".join(read()) and read()[-1] == "Not compared"
    point_at(browser, ".trend--score", 3, 5)
    assert read()[-1] == "Since first: −0.2 s (−13.3%)"
    # Leaving the chart goes back to the latest recording.
    browser.js("document.querySelector('.trend--score canvas').dispatchEvent(new PointerEvent('pointerleave'))")
    assert read()[0].endswith("latest")


def test_the_measures_of_trends_and_compare_are_chosen_and_remembered_for_the_test(visits, browser):
    browser.open(visits.page("trends"), ".trend")
    cards = "[...document.querySelectorAll('.trend')].map((card) => card.dataset.measure)"
    before = browser.js(cards)
    assert before[0] == "score"
    browser.click(".picker summary")
    offered = browser.js("[...document.querySelectorAll('.picker__choice')].map((label) => label.innerText.trim())")
    # A joint is offered once, as its range; its lowest and highest angle are two small boxes after it.
    joints = browser.js("""[...document.querySelectorAll('.picker__joint')].map((joint) => [joint.querySelector('.picker__choice').innerText.trim(),
        ...[...joint.querySelectorAll('.picker__end')].map((end) => end.innerText.trim())])""")
    assert len(joints) > 0 and all(ends == ["lowest", "highest"] and ": " not in name and name in offered for name, *ends in joints)
    ends = 2 * len(joints)
    added = browser.js("""(() => { const box = [...document.querySelectorAll('.picker__choice input')].find((input) => !input.checked);
        box.click(); return box.parentElement.innerText.trim(); })()""")
    assert len(browser.js(cards)) == len(before) + 1 and added in offered
    assert browser.lines(".picker summary") == [f"Measures ({len(before)} of {len(offered) + ends})"]
    # A joint's range is charted like any other measure, and its lowest angle can be added to it.
    for box, key in ((".picker__joint .picker__choice input", "_range"), (".picker__joint .picker__end input", "_min")):
        browser.click(box)
        assert browser.js(cards)[-1].startswith("rom_") and browser.js(cards)[-1].endswith(key)
        browser.click(box)
    assert len(browser.js(cards)) == len(before) + 1
    browser.open(visits.page("trends"), ".trend")
    assert len(browser.js(cards)) == len(before) + 1
    # The table keeps a choice of its own.
    browser.click("[role=tab]", "Compare")
    browser.wait_for("!!document.querySelector('.compare__table')")
    rows = "[...document.querySelectorAll('.compare__table tbody tr[data-measure]')].map((row) => row.dataset.measure)"
    assert browser.js(rows) == before
    browser.click(".picker summary")
    browser.click(".picker__all button", "All")
    assert len(browser.js(rows)) == len(offered) + 1
    browser.click(".picker__all button", "None")
    assert browser.js(rows) == ["score"]
    browser.open(visits.page("compare"), ".compare__table")
    assert browser.js(rows) == ["score"]
    # What a measure means is the tip of its name.
    browser.click(".picker summary")
    browser.click(".picker__all button", "Main ones")
    assert browser.js("[...document.querySelectorAll('.compare__table tbody th .term')].length") >= 1
    # Esc closes the list wherever the focus is: Safari does not focus a clicked box, so the page listens for the key.
    assert browser.js("document.querySelector('.picker').open")
    browser.js("document.activeElement.blur(); document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' }))")
    assert not browser.js("document.querySelector('.picker').open")
    assert browser.js("document.activeElement === document.querySelector('.picker summary')")
    # Left as it was found, for the tests that follow.
    browser.js("localStorage.clear()")


def test_a_scope_the_server_refuses_shows_its_sentences_in_compare_and_in_the_report(visits, browser):
    refusal = "The analysis of the recording of Apr 13, 2026, 11:20 AM is not complete; analyze it first."
    browser.open(visits.page("compare", "peg_left_1", "peg_left_waiting"), ".tabs__pane:not([hidden]) .state__title")
    said = browser.lines(".tabs__pane:not([hidden]) .state")
    assert said == ["The recordings could not be compared", refusal, "Back to the recordings"]
    browser.open(visits.page("report", "peg_left_1", "peg_left_waiting"), ".assistant__refused")
    said = browser.lines(".assistant__refused")
    assert said == ["The report could not be written", refusal, "Back to the recordings"]
    # The way back leads to the list, where the recording can be taken out of the selection.
    browser.click(".assistant__refused button", "Back to the recordings")
    assert browser.js(SELECTED_TAB) == "Recordings"
    box = f".recordings tbody tr:has(a[href$='{visits.ids['peg_left_waiting']}']) input"
    assert browser.js(f"[document.querySelector(\"{box}\").checked, document.querySelector(\"{box}\").disabled]") == [True, False]
    browser.click(box)
    assert browser.js(f"document.querySelector(\"{box}\").disabled")


def test_a_result_older_than_the_latest_corrections_says_so_in_the_list_and_cannot_be_chosen(visits, browser):
    """Only a recording analyzed to the end, with the corrections as they are now, can be put in scope."""
    older, earlier = visits.ids["peg_right_2"], visits.ids["peg_right_1"]
    box = lambda recording: f"document.querySelector(\".recordings tbody tr:has(a[href$='{recording}']) input\")"  # noqa: E731
    state = f".recordings tbody tr:has(a[href$='{older}']) .recordings__score"
    workspace = Workspace.for_recording(visits.library, PATIENT, older)
    before = workspace.review()
    browser.open(visits.page("recordings"), ".recordings")
    assert browser.js(f"[{box(older)}.disabled, {box(earlier)}.disabled, {box(visits.ids['peg_left_waiting'])}.disabled]") == [False, False, True]
    # The hand is corrected outside this page, as another window of the app would: the result is now the older one.
    workspace.save_review({**before, "hand": "left"})
    try:
        browser.open(visits.page("recordings"), ".recordings")
        assert browser.lines(state) == ["Computed before the latest corrections", "Read the test again"]
        assert browser.js(f"[{box(older)}.disabled, {box(older)}.checked, {box(earlier)}.disabled]") == [True, False, False]
        # The box in the heading takes in only what can be chosen.
        browser.click(".recordings thead input")
        assert browser.js(f"[{box(older)}.checked, {box(earlier)}.checked]") == [False, True]
        # On the Overview it has no score to select either, as the recording that was never analyzed has none.
        browser.click("[role=tab]", "Overview")
        browser.wait_for("!!document.querySelector('.visits__cell')")
        assert sorted(browser.js("[...document.querySelectorAll('.visits__cell--pending[aria-disabled=true]')].map((cell) => cell.innerText)")) == [
            "Computed before the latest corrections", "Not analyzed yet"]
        # If it is named in an address anyway, it is refused in the server's words, in the table and in the report.
        refusal = ("The results of the recording of Mar 16, 2026, 9:45 AM were computed before the latest change to its test, hand, "
                   "trial times or penalties; have the test read again.")
        browser.open(visits.page("compare", "peg_right_1", "peg_right_2"), ".tabs__pane:not([hidden]) .state__title")
        assert browser.lines(".tabs__pane:not([hidden]) .state") == ["The recordings could not be compared", refusal, "Back to the recordings"]
        browser.open(visits.page("report", "peg_right_1", "peg_right_2"), ".assistant__refused")
        assert browser.lines(".assistant__refused") == ["The report could not be written", refusal, "Back to the recordings"]
    finally:
        workspace.save_review(before)
    # With the correction taken back, the result is the current one again and the recording can be chosen.
    browser.open(visits.page("recordings"), ".recordings")
    assert browser.js(f"[{box(older)}.disabled, document.querySelector(\"{state}\").innerText.includes('Computed before')]") == [False, False]


SECTIONS = "[...document.querySelectorAll('.assistant-report__section')].map((section) => section.querySelector('h3').firstChild.textContent)"


def test_the_report_is_written_in_the_format_chosen_and_says_what_the_check_came_to(visits, browser):
    browser.open(visits.page("report", "peg_right_1", "peg_right_4"), ".assistant-report__paper")
    browser.js("localStorage.clear()")
    browser.open(visits.page("report", "peg_right_1", "peg_right_4"), ".assistant-report__paper")
    assert browser.lines(".assistant-report__title") == [f"Dexterity test results: {PATIENT}"]
    assert browser.js("document.querySelector('#assistant-format').value") == "narrative"
    assert browser.js(SECTIONS)[0] == "Findings"
    # Written by the software alone: the check has nothing to check, and says so.
    assert browser.lines(".assistant-report__verdict") == ["Check skipped"]
    assert browser.js("document.querySelectorAll('.assistant-report__section[data-source=model]').length") == 0
    assert browser.lines(".assistant-report__signature") == [f"Signed: {REVIEWER}    Date: {datetime.now():%b} {datetime.now().day}, {datetime.now().year}"]
    # Another format: the same findings under that format's headings.
    browser.js("(() => { const select = document.querySelector('#assistant-format'); select.value = 'soap'; select.dispatchEvent(new Event('change')); })()")
    browser.wait_for(f"{SECTIONS}.includes('Objective')")
    assert [title for title in browser.js(SECTIONS) if title in ("Subjective", "Objective", "Assessment", "Plan")] == [
        "Subjective", "Objective", "Assessment", "Plan"]
    wait_text(browser, ".assistant-report__meta", "SOAP")
    # The language model is offered because one is set and answers; asked, it writes the closing part, which is labelled.
    assert browser.js("!document.querySelector('.assistant-report__model').hidden")
    asked = len(visits.model.asked)
    browser.click(".assistant-report__model input")
    browser.wait_for("document.querySelectorAll('.assistant-report__section[data-source=model]').length > 0")
    assert len(visits.model.asked) > asked
    assert browser.js("[...document.querySelectorAll('.assistant-report__section[data-source=model] .tag')].every((tag) => "
                      f"tag.textContent === 'Written by the language model {MODEL}')")
    assert browser.js("document.querySelector('.assistant-report__section[data-source=software] .tag')") is None
    assert browser.lines(".assistant-report__verdict") == ["Check passed"]
    # The software's findings are short lines, one statement each, under a line that names each recording. What a line
    # leaves out is in its hover help, and the only thing after it is, in small type, the moment it links to.
    lines = "[...document.querySelectorAll('.assistant-report__section[data-source=software] .assistant-report__sentences li')]"
    leads = browser.js(f"{lines}.filter((line) => line.dataset.role === 'lead').map((line) => line.innerText.slice(0, 13))")
    assert len(leads) >= 2 and set(leads) == {"Recording of "}
    assert browser.js("document.querySelectorAll('.assistant-report__paper .assistant__ref[data-kind=measure]').length") == 0
    timed = "document.querySelector('.assistant-report__paper .assistant__line[data-kind=time]')"
    assert browser.js(f"[{timed}.getAttribute('role'), {timed}.tabIndex, /\\d.s$/.test({timed}.querySelector('.assistant__at').textContent)]") == ["button", 0, True]
    browser.js(f"{timed}.dispatchEvent(new PointerEvent('pointerover', {{ bubbles: true, pointerType: 'mouse' }}))")
    assert "Select to show this moment" in browser.wait_for("(() => { const box = document.getElementById('tip'); return box && !box.hidden && box.innerText; })()")
    # The sentence itself is what is selected, by the pointer or the keyboard: it leads to that moment of its recording.
    browser.js(f"{timed}.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', bubbles: true }}))")
    browser.wait_for("location.hash.includes('/recording/') && location.hash.includes('t=')")


def test_an_edited_report_is_kept_for_its_recordings_and_format_until_it_is_generated_again(visits, browser):
    route = visits.page("report", "peg_right_3")
    browser.open(route, ".assistant-report__paper")
    # The format last chosen is remembered; this test starts from the first one.
    browser.js("localStorage.clear()")
    browser.open(route, ".assistant-report__paper")
    browser.click(".assistant__tools button", "Edit")
    assert browser.js("document.querySelector('.assistant-report__editor').value").startswith("Findings")
    browser.js("""(() => { const box = document.querySelector('.assistant-report__editor');
        box.value = 'Seen with her mother.\\nPegs placed with a lateral pinch.'; })()""")
    browser.click(".assistant-report__editing button", "Cancel")
    assert browser.js("document.querySelector('.assistant-report__edited')") is None
    browser.click(".assistant__tools button", "Edit")
    browser.js("""(() => { const box = document.querySelector('.assistant-report__editor');
        box.value = 'Seen with her mother.\\nPegs placed with a lateral pinch.'; })()""")
    browser.click(".assistant-report__editing button", "Save")
    browser.wait_for("!!document.querySelector('.assistant-report__edited')")
    assert browser.lines(".assistant-report__own") == ["Seen with her mother.", "Pegs placed with a lateral pinch."]
    assert browser.lines(".assistant-report__check") == ["Edited text: the software has not checked your wording."]
    (stored,) = visits.api(f"api/patients/{PATIENT}/reports").values()
    assert stored["recordings"] == [visits.ids["peg_right_3"]] and stored["edited"] and stored["reviewer"] == REVIEWER
    assert stored["text"].startswith("Seen with her mother.")
    # It is there again after a reload, for this format and no other.
    browser.open(route, ".assistant-report__edited")
    assert browser.lines(".assistant-report__own")[0] == "Seen with her mother."
    browser.js("(() => { const select = document.querySelector('#assistant-format'); select.value = 'bullets'; select.dispatchEvent(new Event('change')); })()")
    wait_text(browser, ".assistant-report__meta", "Bullets")
    assert browser.js("document.querySelector('.assistant-report__edited')") is None
    browser.js("(() => { const select = document.querySelector('#assistant-format'); select.value = 'narrative'; select.dispatchEvent(new Event('change')); })()")
    browser.wait_for("!!document.querySelector('.assistant-report__edited')")
    # Generating again asks first, and then the software's text is shown again.
    browser.js("window.confirm = (text) => { window.asked = text; return true; }")
    browser.click(".assistant__bar button", "Generate again")
    browser.wait_for("!document.querySelector('.assistant-report__edited') && !!document.querySelector('.assistant-report__section')")
    assert "removes your edited text" in browser.js("window.asked")
    assert visits.api(f"api/patients/{PATIENT}/reports") == {}


def test_printing_the_report_prints_the_report_alone_with_the_signature_and_the_notice(visits, browser):
    browser.open(visits.page("report", "peg_right_1", "peg_right_4"), ".assistant-report__paper")
    visible = """[...document.querySelectorAll('body *')].filter((e) => e.children.length === 0 && e.innerText?.trim() && e.checkVisibility())
        .map((e) => e.innerText.trim())"""
    browser.js("window.print = () => { window.printed = true; }")
    browser.click(".assistant__tools button", "Print")
    browser.page("Emulation.setEmulatedMedia", media="print")
    try:
        printed = browser.js(visible)
    finally:
        browser.page("Emulation.setEmulatedMedia", media="")
    assert browser.js("window.printed")
    assert printed[0] == f"Dexterity test results: {PATIENT}" and printed[1].startswith("Written ")
    assert any(text.startswith(f"Signed: {REVIEWER}") for text in printed) and printed[-1].startswith("Research measurement tool, not a medical device.")
    assert "Check skipped" in printed
    # Nothing of the page around it, and nothing to press.
    assert not {"Recordings", "Overview", "Generate again", "Edit", "Print", "measure", "SCOPE"} & set(printed)
    # Once printed, the page is as before.
    browser.js("window.dispatchEvent(new Event('afterprint'))")
    assert browser.js("document.querySelector('.assistant-print')") is None and browser.js(SELECTED_TAB) == "Report"
    # The browser's own Print does the same while the report is open.
    browser.js("window.dispatchEvent(new Event('beforeprint'))")
    assert browser.js("document.querySelectorAll('.assistant-print .assistant-report__paper').length") == 1
    browser.js("window.dispatchEvent(new Event('afterprint'))")


TURNS = """[...document.querySelectorAll('.assistant-chat__turn')].map((turn) => ({role: turn.dataset.role, refused: turn.dataset.refused ?? null,
    text: turn.querySelector('p:not(.assistant-chat__label)').innerText.trim()}))"""


def ask(browser: Chrome, question: str, answers: int) -> None:
    """Type a question, send it with Enter, and wait for its answer: the ``answers``-th of the conversation."""
    browser.js(f"""(() => {{ const box = document.querySelector('#assistant-question'); box.value = {json.dumps(question)};
        box.dispatchEvent(new KeyboardEvent('keydown', {{ key: 'Enter', bubbles: true, cancelable: true }})); }})()""")
    browser.wait_for(f"document.querySelectorAll('.assistant-chat__turn[data-role=assistant]:not(.assistant-chat__turn--waiting)').length === {answers}")
    browser.settle(0.2)


def test_the_chat_answers_from_the_results_refuses_plainly_and_keeps_the_conversation(visits, browser):
    route = visits.page("chat", "peg_right_1", "peg_right_4")
    browser.open(route, ".assistant-chat__suggestion")
    assert browser.js("document.querySelector('.assistant-chat__model').hidden")
    assert browser.js("[...document.querySelectorAll('.assistant-chat__suggestion')].map((b) => b.textContent)") == [
        "Which measures changed most between these recordings?", "How did the score change?", "What limits trust in these recordings?"]
    # Shift+Enter starts a new line and sends nothing.
    browser.js("""(() => { const box = document.querySelector('#assistant-question'); box.value = 'What was';
        box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', shiftKey: true, bubbles: true, cancelable: true })); })()""")
    assert browser.js(TURNS) == []
    asked = len(visits.model.asked)
    ask(browser, "What was the time to complete?", 1)
    question, answer = browser.js(TURNS)
    assert question == {"role": "clinician", "refused": None, "text": "What was the time to complete?"}
    assert answer["role"] == "assistant" and answer["refused"] is None and "1.5 s" in answer["text"].replace("\N{NO-BREAK SPACE}", " ")
    # The model was asked, and was not given the patient's name or a date.
    assert len(visits.model.asked) == asked + 1
    sent = json.dumps(visits.model.asked[-1])
    assert PATIENT not in sent and "2026" not in sent and "What was the time to complete?" in sent
    # The answer says how it came about, lists the facts it used, and leads to what it speaks of.
    assert MODEL in browser.js("document.querySelector('.assistant-chat__detail').innerText")
    assert browser.js("document.querySelector('.assistant-chat__facts summary').textContent").startswith("Facts used (")
    assert browser.js("document.querySelectorAll('.assistant-chat__facts li').length") >= 1
    assert browser.js("document.querySelectorAll('.assistant-chat__turn[data-role=assistant] .assistant__ref').length") >= 1
    # A question the results cannot answer is refused in plain words, and no model is asked.
    ask(browser, "Is that normal for a child of her age?", 2)
    refused = browser.js(TURNS)[-1]
    assert refused["refused"] == "true" and len(visits.model.asked) == asked + 1
    assert browser.js("[...document.querySelectorAll('.assistant-chat__turn[data-refused] .assistant-chat__label')].map((p) => p.textContent)") == ["Not answered"]
    # A suggested question is asked with one press.
    browser.click(".assistant-chat__suggestion", "How did the score change?")
    browser.wait_for("document.querySelectorAll('.assistant-chat__turn[data-role=assistant]:not(.assistant-chat__turn--waiting)').length === 3")
    # The conversation is kept with the patient's results: it is there after a reload, and for the server.
    before = browser.js(TURNS)
    assert [turn["role"] for turn in before] == ["clinician", "assistant"] * 3
    browser.open(route, ".assistant-chat__turn")
    assert browser.js(TURNS) == before
    assert len(visits.api(f"api/patients/{PATIENT}/chat")["turns"]) == 6
    # One quiet line by the question box says what matters; the server's own sentences are its hover help.
    assert browser.js("document.querySelector('.assistant-chat__notice').innerText") == "Stays on this computer. Leave names out."
    browser.js("document.querySelector('.assistant-chat__notice').dispatchEvent(new PointerEvent('pointerover', { bubbles: true, pointerType: 'mouse' }))")
    assert visits.api(f"api/patients/{PATIENT}/chat")["notice"] in browser.wait_for(
        "(() => { const box = document.getElementById('tip'); return box && !box.hidden && box.innerText; })()")
    # Once the conversation runs, the suggested questions fold into one line.
    assert browser.js("(() => { const more = document.querySelector('.assistant-chat__more'); return [more.open, more.querySelector('summary').textContent]; })()") == [
        False, "Suggested questions"]
    # Clear asks first; declined, nothing changes; accepted, the conversation is gone here and on the server.
    browser.js("window.confirm = () => false")
    browser.click(".assistant-chat__clear")
    assert len(browser.js(TURNS)) == 6
    browser.js("window.confirm = () => true")
    browser.click(".assistant-chat__clear")
    browser.wait_for("document.querySelectorAll('.assistant-chat__turn').length === 0")
    assert visits.api(f"api/patients/{PATIENT}/chat")["turns"] == []


def test_an_answer_marks_the_recording_and_the_measure_it_is_about_and_leaves_the_scope(visits, browser):
    browser.open(visits.page("chat"), ".assistant-chat__suggestion")
    assert browser.js(SCOPE) == DEFAULT_SCOPE
    ask(browser, "What was the time to complete on March 30?", 1)
    assert browser.lines(".assistant-chat__moved") == ["View updated"]
    # The next question is still about the same recordings.
    assert browser.js(SCOPE) == DEFAULT_SCOPE
    browser.click("[role=tab]", "Trends")
    browser.wait_for("!!document.querySelector('.trend')")
    assert browser.js("[...document.querySelectorAll('.trend--lit')].map((card) => card.dataset.measure)") == ["score"]
    browser.click("[role=tab]", "Overview")
    # The recording the question named. The model receives only the sentences on that recording, so the stand-in's
    # answer, the first value it received, is about it as well.
    assert browser.js("[...document.querySelectorAll('.visits__cell--lit')].map((cell) => cell.innerText.replace(/\\s+/g, ''))") == ["1.3"]
    browser.click("[role=tab]", "Recordings")
    assert visits.ids["peg_right_3"] in browser.js("[...document.querySelectorAll('.recordings__row--lit th a')].map((a) => a.hash.split('/').pop())")
    browser.js("window.confirm = () => true")
    browser.click("[role=tab]", "Chat")
    browser.click(".assistant-chat__clear")
    browser.wait_for("document.querySelectorAll('.assistant-chat__turn').length === 0")


def test_without_a_language_model_the_report_does_not_offer_one_and_the_chat_says_so_and_still_answers(visits, browser):
    browser.open(visits.page("recordings", "peg_right_4"), ".recordings")
    # The page is told that no model is chosen, before the panels ask.
    browser.js("""(() => { const real = window.fetch;
        window.fetch = async (url, options) => { const answer = await real(url, options);
          if (!String(url).endsWith('/api/system')) return answer;
          const system = await answer.json();
          return new Response(JSON.stringify({ ...system, language_model: { configured: '', reachable: false, available: [] } }),
            { headers: { 'Content-Type': 'application/json' } }); }; })()""")
    browser.click("[role=tab]", "Report")
    browser.wait_for("!!document.querySelector('.assistant-report__paper')")
    assert browser.js("document.querySelector('.assistant-report__model').hidden")
    browser.click("[role=tab]", "Chat")
    browser.wait_for("!document.querySelector('.assistant-chat__model').hidden")
    assert browser.lines(".assistant-chat__model") == ["No language model is chosen, so answers list the matching facts only. Settings"]
    assert browser.js("document.querySelector('.assistant-chat__model a').hash") == "#/settings"
    ask(browser, "What was the time to complete?", 1)
    assert "1.21" in browser.js(TURNS)[-1]["text"]
    browser.js("window.confirm = () => true")
    browser.click(".assistant-chat__clear")
    browser.wait_for("document.querySelectorAll('.assistant-chat__turn').length === 0")


# ---------------------------------------------------------------------------
# One of each id, the range of motion in a report of several recordings, a comparison of many
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("width", WIDTHS)
def test_no_tab_of_the_patients_page_has_two_elements_with_the_same_id(visits, browser, width):
    twice = """Object.fromEntries(Object.entries([...document.querySelectorAll('[id]')].reduce((seen, element) =>
        ({ ...seen, [element.id]: (seen[element.id] ?? 0) + 1 }), {})).filter(([, count]) => count > 1))"""
    browser.open(visits.page("recordings"), TABS["recordings"], width)
    # Every tab shown in one visit to the page: a tab that was left stays built behind the one that is showing.
    for tab, ready in TABS.items():
        browser.click("[role=tab]", tab.capitalize())
        browser.wait_for(f"!!document.querySelector({json.dumps(ready)})")
        assert browser.js(twice) == {}, tab
    assert browser.js("['#assistant-format', '#assistant-question'].map((id) => document.querySelectorAll(id).length)") == [1, 1]


def test_a_report_on_several_recordings_gives_the_range_of_motion_only_when_asked_and_remembers_the_choice(visits, browser):
    choice = "document.querySelector('.assistant-report__rom')"
    browser.open(visits.page("report", "peg_right_1", "peg_right_4"), ".assistant-report__paper")
    browser.js("localStorage.clear()")
    # One recording has its range of motion in any case, so there is nothing to choose.
    browser.open(visits.page("report", "peg_right_4"), ".assistant-report__paper")
    assert browser.js(f"{choice}.hidden") and "Range of motion" in browser.js(SECTIONS)
    # Several: offered, off, with what it does a hover away.
    browser.open(visits.page("report", "peg_right_1", "peg_right_4"), ".assistant-report__paper")
    assert browser.js(f"[{choice}.hidden, {choice}.innerText.trim(), {choice}.querySelector('input').checked]") == [False, "Include range of motion", False]
    assert "Range of motion" not in browser.js(SECTIONS)
    browser.js(f"{choice}.dispatchEvent(new PointerEvent('pointerover', {{ bubbles: true, pointerType: 'mouse' }}))")
    assert "range of motion of each joint" in browser.wait_for("(() => { const box = document.getElementById('tip'); return box && !box.hidden && box.innerText; })()")
    browser.click(".assistant-report__rom input")
    browser.wait_for(f"{SECTIONS}.includes('Range of motion')")
    # The choice is the clinician's way of working, kept in this browser.
    browser.open(visits.page("report", "peg_right_1", "peg_right_4"), ".assistant-report__paper")
    browser.wait_for(f"{SECTIONS}.includes('Range of motion')")
    assert browser.js(f"{choice}.querySelector('input').checked")
    browser.click(".assistant-report__rom input")
    browser.wait_for(f"!{SECTIONS}.includes('Range of motion')")


@pytest.mark.parametrize("width", (1280, 1440))
def test_a_comparison_of_five_recordings_keeps_its_last_column_in_view(visits, browser, width):
    browser.open(visits.page("compare", "peg_right_1", "peg_right_1b", "peg_right_2", "peg_right_3", "peg_right_4"), ".compare__table", width)
    browser.settle(0.4)
    scroll = "document.querySelector('.compare__scroll')"
    assert browser.js("document.querySelectorAll('.compare__table thead th').length") == 7
    assert browser.js(f"{scroll}.scrollWidth - {scroll}.clientWidth") == 0
    last = "[...document.querySelectorAll('.compare__table thead th')].pop()"
    assert browser.js(f"{last}.innerText") == "In time order"
    assert browser.js(f"{last}.getBoundingClientRect().right <= {scroll}.getBoundingClientRect().right + 1")
    # Set closer, a value keeps its mark and says its status to a screen reader and on hover.
    if browser.js(f"{scroll}.classList.contains('compare__scroll--dense')"):
        assert browser.js("[...document.querySelectorAll('.compare__table .value__status')].every((word) => word.textContent && word.getBoundingClientRect().width <= 1)")
