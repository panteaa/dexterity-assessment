"""The local web server: static app files plus the JSON API in docs/api.md.

The server is meant for one clinician on one computer. It listens on the loopback
address, so other computers cannot reach it. Among the web pages open in a browser
on this computer, it answers only its own. Requests from any other page are refused,
including another program's page on another port, and no page may embed the app in
a frame. It serves exactly three kinds of things: the app's own files, JSON built
from the result folders, and the preview videos and binary series named in a
result. It never serves a path taken from a request.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.metadata
import io
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Literal

from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ue_assess import chat, compare, report
from ue_assess.config import (APP_NAME, PROJECT_ROOT, REVIEWER_CHARACTERS, SETTING_KINDS, Settings, load_settings, migrate_settings,
                              save_settings, settings_notes, settings_problems)
from ue_assess.io.data_folders import TASKS, Patient, RecordingEntry, scan_data_folders
from ue_assess.pipeline import REVIEW_READ, hand_models, older_than_review, older_than_settings, review_times
from ue_assess.pose.download import MODEL_FILES, ModelFetch, copy_models, missing_model_files
from ue_assess.results import answered, name_cameras
from ue_assess.server.jobs import JobQueue
from ue_assess.workspace import STEPS, Workspace, read_json, safe_name, write_json

# pyproject.toml is the one place the version is written.
VERSION = importlib.metadata.version("ue-assess")
WEBAPP = PROJECT_ROOT / "webapp"

# Files of a result folder that may be sent to the browser. Anything else in the
# folder (detections, calibration internals, the review file) is reached only
# through the JSON API.
SERVABLE = re.compile(r"^(video_[A-Za-z0-9]+\.mp4|skeleton\.f32|skeleton_quality\.u8|overlay_[A-Za-z0-9]+\.f32|curves\.f32)$")
# The names under which a browser on this computer reaches the server.
LOCAL_HOSTS = ("127.0.0.1", "localhost", "[::1]")

# Why a recording that is not ready cannot be used in a comparison or a note. The
# recording is named by its date and time, the same way as in the note. The patient
# list shows no score for it either, because an earlier analysis may not hold anymore.
NOT_READY = {
    "running": "The recording of {when} is being analyzed; try again when that is done.",
    "waiting": "The analysis of the recording of {when} is not complete; analyze it first.",
    "failed": "The last analysis of the recording of {when} failed; analyze it again first.",
    "outdated": "The recording of {when} was analyzed by an earlier version of the software; analyze it again first.",
}
# Why a recording cannot be used when it is out of date only because Settings now selects another reference camera.
OTHER_REFERENCE = "The recording of {when} was analyzed with a different reference camera than Settings now names; analyze it again first."

# How long a scan of the data folders is reused, in seconds. Scanning reads many
# directory entries, possibly on an external drive; the app polls far more often
# than recordings appear.
SCAN_SECONDS = 20.0


class Strict(BaseModel):
    """Reject fields the API does not know, so a typo cannot be silently dropped. Also reject NaN and infinity, which
    are not valid times or scores and could not be stored."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Penalties(Strict):
    """How often each penalized thing happened in a Functional Dexterity Test."""

    supination: int = Field(0, ge=0, le=99)
    board_touch: int = Field(0, ge=0, le=99)
    drop: int = Field(0, ge=0, le=99)


class ClinicianScore(Strict):
    value: float
    unit: str
    method: str = ""


class Mark(Strict):
    """A moment the clinician marked on the timeline, or a span of it when it has an end."""

    t: float = Field(ge=0)
    t_end: float | None = Field(None, ge=0)
    label: str = Field(max_length=200)
    kind: str = Field("", max_length=30)  # a short tag of the clinician's own ("regrasp", "drop")


class Review(Strict):
    """What a clinician may enter for a recording (docs/api.md)."""

    task: Literal[TASKS] | None = None
    hand: Literal["left", "right"] | None = None
    trial_start_s: float | None = Field(None, ge=0)
    trial_end_s: float | None = Field(None, ge=0)
    # None until the clinician has entered penalties; all zeros means "none occurred".
    penalties: Penalties | None = None
    clinician_score: ClinicianScore | None = None
    excluded: bool = False
    note: str = Field("", max_length=5000)
    marks: list[Mark] = Field(default_factory=list, max_length=500)
    reviewer: str = Field("", max_length=REVIEWER_CHARACTERS)


class ProcessRequest(Strict):
    from_step: Literal[STEPS] | None = Field(None, alias="from")


class Selection(Strict):
    patient: str
    recordings: list[str] = Field(min_length=1, max_length=50)
    # The format of the report; left out by the note page of earlier versions (report.build).
    format: Literal[tuple(report.FORMATS)] | None = None
    prose: bool = False
    # Whether the report includes the range-of-motion section. When left out, only a report on a single recording does.
    rom: bool | None = None


class Question(Strict):
    patient: str
    recordings: list[str] = Field(min_length=1, max_length=50)
    question: str = Field(min_length=1, max_length=500)


class Turn(Strict):
    role: Literal["clinician", "assistant"]
    text: str = Field(max_length=4000)


class ChatQuestion(Question):
    """A question for the chat, with the turns of the conversation before it, oldest first."""

    history: list[Turn] = Field(default_factory=list, max_length=chat.THREAD_TURNS)


class SettingsBody(Strict):
    """The type of each setting. The values are checked by config.settings_problems."""

    data_folders: list[str]
    library_folder: str
    models_folder: str
    frame_stride: int
    use_second_hand_model: bool
    reference_camera: str = ""
    camera_names: dict[str, str] = Field(default_factory=dict)
    marker_check_line_mm: float = 100.0
    bbt_seconds: float = 60.0
    fdt_time_limit_s: float = 120.0
    reviewer: str = ""
    ollama_url: str
    ollama_model: str


class Interpretation(Strict):
    """The clinician's own reading of a set of recordings, written on the Note page."""

    recordings: list[str] = Field(min_length=1, max_length=50)
    text: str = Field(max_length=10000)
    reviewer: str = Field("", max_length=REVIEWER_CHARACTERS)


# The most reports kept for one patient: one per format and selection of recordings, each up to 20,000 characters.
MAX_REPORTS = 200


class EditedReport(Strict):
    """A report as the clinician left it: the text of one format for one set of recordings."""

    recordings: list[str] = Field(min_length=1, max_length=50)
    format: Literal[tuple(report.FORMATS)]
    text: str = Field(max_length=20000)
    edited: bool = False  # whether the clinician changed the text the software wrote
    reviewer: str = Field("", max_length=REVIEWER_CHARACTERS)


class ModelSource(Strict):
    """A folder that holds the model files, copied from another computer, for a computer without internet."""

    folder: str = Field(min_length=1, max_length=4096)


class DataFolders:
    """Cached view of the data folders."""

    def __init__(self) -> None:
        self._patients: dict[str, Patient] = {}
        self._scanned = 0.0
        self._roots: tuple[str, ...] = ()

    def patients(self, settings: Settings, fresh: bool = False) -> dict[str, Patient]:
        roots = tuple(settings.data_folders)
        if fresh or roots != self._roots or time.monotonic() - self._scanned > SCAN_SECONDS:
            self._patients = {p.id: p for p in scan_data_folders(settings.data_roots())}
            self._scanned, self._roots = time.monotonic(), roots
        return self._patients

    def entry(self, settings: Settings, patient: str, recording: str) -> RecordingEntry:
        found = self.patients(settings).get(patient)
        for entry in found.recordings if found else ():
            if entry.id == recording:
                return entry
        raise HTTPException(404, "No such recording.")


def recording_state(ws: Workspace, busy: bool, settings: Settings) -> tuple[str, dict]:
    """Overall state of a recording's analysis and the state of each step.

    A step that ran with settings different from the current ones (pipeline.older_than_settings)
    is out of date, and so is every step after it.
    """
    status = ws.status()
    steps = {step: {"state": ws.step_state(step), **{k: status[step][k] for k in ("message", "technical", "progress") if step in status and k in status[step]}}
             for step in STEPS}
    if moved := older_than_settings(ws, settings):
        for step in STEPS[STEPS.index(moved):]:
            if steps[step]["state"] == "done":
                steps[step]["state"] = "outdated"
    states = [s["state"] for s in steps.values()]
    if busy or "running" in states:
        # A step left "running" by a server that was stopped is not running now.
        overall = "running" if busy else "waiting"
    elif "failed" in states:
        overall = "failed"
    elif "outdated" in states:
        overall = "outdated"
    elif all(s == "done" for s in states):
        overall = "ready"
    else:
        overall = "waiting"
    return overall, steps


def summarize(entry: RecordingEntry, settings: Settings, jobs: JobQueue) -> dict:
    """One row of a patient's recording list."""
    ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
    state, steps = recording_state(ws, jobs.is_busy(entry.patient, entry.id), settings)
    result = read_json(ws.path("result.json")) or {}
    review = ws.review()
    task = result.get("task") or {}
    selection = task.get("selection") or {}
    return {
        "id": entry.id,
        "name": entry.name,
        "started_at": entry.started_at.isoformat() if entry.started_at else None,
        "duration_s": entry.duration_s,
        "path_hint": entry.path_hint,
        "cameras": len(entry.cameras),
        "state": state,
        "steps": steps,
        "task": task.get("task") or review.get("task") or None,
        "task_hint": entry.task_hint,
        "task_source": selection.get("source", "none"),
        "hand": (result.get("tested_hand") or {}).get("side"),
        "hand_source": (result.get("tested_hand") or {}).get("source"),
        "trial_status": (task.get("trial") or {}).get("status"),
        "outcome": {"label": task.get("outcome_label"), **task["outcome"]} if task.get("outcome") else None,
        "quality": (result.get("quality") or {}).get("overall"),
        "older_than_review": bool(result) and older_than_review(ws) is not None,
        "older_than_settings": older_than_settings(ws, settings) is not None,
        "excluded": bool(review.get("excluded")),
        "note": review.get("note", ""),
    }


def from_own_page(request: Request) -> bool:
    """Whether a request comes from one of this server's own pages, or from no web page.

    A web page elsewhere (another site, or another program's page on this computer)
    could otherwise make the browser act on this server: by pointing a name at
    127.0.0.1, by posting a form, or by loading the app or one of its files into
    itself. The browser states the server it is talking to (Host), the page a request
    comes from (Origin) and how that page relates to this server (Sec-Fetch-Site), and
    no page's script can change them. A program that is not a browser can send
    anything, which is why the server also listens on the loopback address only.
    """
    port = request.scope["server"][1]
    host = (request.headers.get("host") or "").lower()
    # Browsers leave out the port when it is the default one of http.
    if host not in {name if port == 80 else f"{name}:{port}" for name in LOCAL_HOSTS}:
        return False
    origin = request.headers.get("origin")
    if origin is not None and origin.lower() != f"http://{host}":
        return False
    # A link on another page may still open the app, since the page that opens is the
    # app's own. Loading the app, or any of its files, into another page is refused.
    opened = (request.method == "GET" and request.headers.get("sec-fetch-mode") == "navigate"
              and request.headers.get("sec-fetch-dest") == "document")
    return opened or request.headers.get("sec-fetch-site") not in ("cross-site", "same-site")


def redo_from(ws: Workspace, asked: str | None) -> str | None:
    """The step to analyze a recording again from: the one asked for (None for only what is missing), but no later
    than the first step that read an older review than the one stored now (pipeline.older_than_review)."""
    stale = older_than_review(ws)
    if stale is None or (asked and STEPS.index(asked) <= STEPS.index(stale)):
        return asked
    return stale


def number_attempts(rows: list[dict]) -> None:
    """Number repeated recordings of the same test and hand on the same day."""
    seen: dict[tuple, int] = {}
    for row in rows:
        day = (row["started_at"] or "")[:10]
        key = (day, row["task"] or row["task_hint"], row["hand"])
        seen[key] = seen.get(key, 0) + 1
        row["attempt"] = seen[key]


def create_app(on_quit: Callable[[], None] | None = None) -> FastAPI:
    """The app. The installed app's launcher (ue_assess.launcher) passes ``on_quit``, which the app's Quit button then
    calls; ``python -m ue_assess serve`` is stopped from the terminal it was started in."""
    app = FastAPI(title="UE dexterity assessment", version=VERSION, docs_url=None, redoc_url=None, openapi_url=None)
    data_folders = DataFolders()
    jobs = JobQueue(load_settings)
    # The launcher asks before quitting while a recording is being analyzed.
    app.state.jobs = jobs
    model_fetch = ModelFetch()

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        if from_own_page(request):
            response = await call_next(request)
        else:
            response = JSONResponse({"detail": "This app only answers requests from its own pages on this computer."},
                                    status_code=403)
        # No page may embed the app in a frame, where a click on a control hidden
        # under something else could change a review or the settings. X-Frame-Options
        # says the same to browsers older than frame-ancestors.
        response.headers["Content-Security-Policy"] = "frame-ancestors 'none'"
        response.headers["X-Frame-Options"] = "DENY"
        # Browsers that do not send Sec-Fetch-Site still keep the videos and series
        # out of other pages' <video>, <img> and <script> elements.
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        if request.url.path.startswith("/api/"):
            # The browser must not keep patient data unless a route says
            # otherwise (the videos and binary series, which are large and re-read
            # on every seek, may be reused after checking that they are unchanged).
            response.headers.setdefault("Cache-Control", "no-store")
        else:
            # The app's own files are checked on every load, so that after an update
            # the browser never runs old modules next to new ones.
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    @app.exception_handler(RequestValidationError)
    async def refused_body(request: Request, error: RequestValidationError) -> JSONResponse:
        """The standard answer to a malformed body. It quotes what was sent; NaN and infinity cannot be written as
        JSON, so they are quoted as words."""
        def quotable(value):
            if isinstance(value, float) and value != value or value in (float("inf"), float("-inf")):
                return str(value)
            if isinstance(value, dict):
                return {key: quotable(item) for key, item in value.items()}
            return [quotable(item) for item in value] if isinstance(value, (list, tuple)) else value

        return JSONResponse({"detail": quotable(jsonable_encoder(error.errors()))}, status_code=422)

    @app.get("/api/patients")
    def patients(refresh: bool = False) -> list[dict]:
        settings = load_settings()
        rows = []
        for patient in data_folders.patients(settings, fresh=refresh).values():
            states = [recording_state(Workspace.for_recording(settings.library, r.patient, r.id), jobs.is_busy(r.patient, r.id), settings)[0]
                      for r in patient.recordings]
            dates = [r.started_at for r in patient.recordings if r.started_at]
            tests: dict[str, int] = {}
            for r in patient.recordings:
                if r.task_hint:
                    tests[r.task_hint] = tests.get(r.task_hint, 0) + 1
            rows.append({
                "id": patient.id,
                "recordings": len(patient.recordings),
                "first": min(dates).isoformat() if dates else None,
                "last": max(dates).isoformat() if dates else None,
                "tests": tests,
                "waiting": sum(s in ("waiting", "outdated") for s in states),
                "running": sum(s == "running" for s in states),
                "failed": sum(s == "failed" for s in states),
            })
        return rows

    @app.get("/api/patients/{patient}")
    def patient_detail(patient: str) -> dict:
        settings = load_settings()
        found = data_folders.patients(settings).get(patient)
        if found is None:
            raise HTTPException(404, "No such patient folder.")
        rows = [summarize(entry, settings, jobs) for entry in found.recordings]
        number_attempts(rows)
        return {"id": found.id, "folders": [str(f) for f in found.folders], "recordings": rows}

    @app.get("/api/recordings/{patient}/{recording}")
    def recording_detail(patient: str, recording: str) -> dict:
        settings = load_settings()
        entry = data_folders.entry(settings, patient, recording)
        ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
        state, steps = recording_state(ws, jobs.is_busy(patient, recording), settings)
        stored = read_json(ws.path("result.json"))
        result = stored or {"recording": entry.to_dict()}
        result["older_than_review"] = stored is not None and older_than_review(ws) is not None
        result["older_than_settings"] = older_than_settings(ws, settings) is not None
        # The stored result carries the review as it was when the analysis ran. The
        # clinician may have typed since, or answered a request in the quality panel.
        result["review"] = ws.review()
        if stored:
            result["quality"] = answered(stored["quality"], result["review"])
            result = name_cameras(result, settings.camera_names)
        result["state"], result["steps"] = state, steps
        return result

    @app.get("/api/recordings/{patient}/{recording}/file/{name}")
    def recording_file(patient: str, recording: str, name: str) -> FileResponse:
        if not SERVABLE.match(name):
            raise HTTPException(404, "No such file.")
        settings = load_settings()
        entry = data_folders.entry(settings, patient, recording)
        path = Workspace.for_recording(settings.library, entry.patient, entry.id).path(name)
        if not path.is_file():
            raise HTTPException(404, "This file has not been produced yet.")
        media = "video/mp4" if name.endswith(".mp4") else "application/octet-stream"
        return FileResponse(path, media_type=media, headers={"Cache-Control": "no-cache"})

    def marked(patient: str, recording: str) -> tuple[str, dict]:
        """The clinician's marks on a recording and the events the software found in it, as an export to keep or to
        open in another program. Also returns the recording's name, for the file name."""
        settings = load_settings()
        entry = data_folders.entry(settings, patient, recording)
        ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
        result, review = read_json(ws.path("result.json")) or {}, ws.review()
        task = result.get("task") or {}
        trial = task.get("trial") or {}
        events = [{"kind": event["kind"], "time": event["time"], "earliest": event.get("earliest"), "latest": event.get("latest"),
                   # Counted from 1, as the app shows a hole or peg place.
                   "place": None if event.get("site") is None else event["site"] + 1, "hand": event.get("hand"),
                   "confidence": event.get("confidence"), "counted": (event.get("evidence") or {}).get("counted", True),
                   "why_not_counted": (event.get("evidence") or {}).get("why_not_counted", ""), "flags": event.get("flags") or [],
                   "source": event.get("source")} for event in task.get("events") or []]
        return entry.name, {
            "recording": entry.id, "started_at": entry.started_at.isoformat() if entry.started_at else None,
            "test": task.get("task"), "hand": (result.get("tested_hand") or {}).get("side"),
            # The camera whose clock every time below follows.
            "timeline_camera": (result.get("calibration") or {}).get("reference"),
            # Whether the events are those of the review as it is now (false after a correction not yet read).
            "events_current": bool(result) and recording_state(ws, jobs.is_busy(patient, recording), settings)[0] == "ready"
            and older_than_review(ws) is None,
            "trial": {key: trial.get(key) for key in ("start", "end", "status")} if trial else None,
            "marks": sorted(review.get("marks") or [], key=lambda mark: mark["t"]), "events": sorted(events, key=lambda event: event["time"]),
        }

    def attached(name: str, kind: str) -> dict:
        """The header that makes the browser save an export as a file. The name is reduced to characters that are safe in a header and a file name."""
        return {"Content-Disposition": f'attachment; filename="marks_{re.sub(r"[^A-Za-z0-9_.-]", "_", name)}.{kind}"'}

    @app.get("/api/recordings/{patient}/{recording}/marks.json")
    def marks_json(patient: str, recording: str) -> JSONResponse:
        name, export = marked(patient, recording)
        return JSONResponse(export, headers=attached(name, "json"))

    @app.get("/api/recordings/{patient}/{recording}/marks.csv")
    def marks_csv(patient: str, recording: str) -> Response:
        name, export = marked(patient, recording)

        def typed(text: str) -> str:
            # A spreadsheet runs a cell that begins with one of these as a formula, even after spaces or a line
            # break. The leading apostrophe keeps what the clinician typed as text.
            return "'" + text if text.lstrip()[:1] in ("=", "+", "-", "@") or text[:1] in ("\t", "\r", "\n") else text

        rows = [{"source": "clinician", "kind": typed(mark.get("kind", "")), "time_s": mark["t"], "end_s": mark.get("t_end", ""),
                 "label": typed(mark["label"])} for mark in export["marks"]]
        rows += [{"source": "software", "kind": event["kind"], "time_s": event["time"], "earliest_s": event["earliest"],
                  "latest_s": event["latest"], "place": event["place"], "hand": event["hand"], "confidence": event["confidence"],
                  "counted": "yes" if event["counted"] else "no", "why_not_counted": event["why_not_counted"],
                  "flags": "; ".join(event["flags"])} for event in export["events"]]
        out = io.StringIO()
        table = csv.DictWriter(out, ["source", "kind", "time_s", "end_s", "label", "earliest_s", "latest_s", "place", "hand", "confidence",
                                     "counted", "why_not_counted", "flags"], restval="")
        table.writeheader()
        table.writerows({key: "" if value is None else value for key, value in row.items()} for row in sorted(rows, key=lambda row: row["time_s"]))
        # The byte-order mark tells Excel that the file is UTF-8; without it a label with an accent opens as two wrong letters.
        return Response("\ufeff" + out.getvalue(), media_type="text/csv; charset=utf-8", headers=attached(name, "csv"))

    @app.put("/api/recordings/{patient}/{recording}/review")
    def save_review(patient: str, recording: str, review: Review) -> dict:
        settings = load_settings()
        entry = data_folders.entry(settings, patient, recording)
        if review.trial_start_s is not None and review.trial_end_s is not None and review.trial_end_s <= review.trial_start_s:
            raise HTTPException(422, "The end of the trial must come after its start.")
        if any(mark.t_end is not None and mark.t_end <= mark.t for mark in review.marks):
            raise HTTPException(422, "The end of a marked span must come after its start.")
        ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
        # A mark is stored with an end or a kind only when it has one, so a plain mark holds just its time and label.
        marks = [{key: value for key, value in mark.model_dump().items() if key in ("t", "label") or value not in (None, "")}
                 for mark in review.marks]
        entered = {**review.model_dump(), "marks": marks, "updated": datetime.now().isoformat(timespec="seconds")}
        # Times on the timeline follow the reference camera's clock. New times were set
        # on the timeline of the result on screen, so that result's reference is stored
        # with them; unchanged times keep the camera stored with them before
        # (pipeline.move_review_times).
        shown = ((read_json(ws.path("result.json")) or {}).get("calibration") or {}).get("reference")

        def times(of: dict) -> list[float]:
            return review_times(of) + [mark["t_end"] for mark in of.get("marks") or [] if mark.get("t_end") is not None]

        def with_clock(before: dict) -> dict:
            follows = before.get("timeline_camera") if times(entered) == times(before) else shown
            return {**entered, "timeline_camera": follows} if follows and times(entered) else entered

        before, stored = ws.update_review(with_clock)
        # The task and measures steps depend on these entries and run again when one
        # of them changed. A note, a mark or an exclusion changes nothing in the
        # analysis. The slow steps before them are left alone even if they are out of
        # date: saving must not start minutes of processing.
        reread = any(before.get(key) != stored.get(key) for key in REVIEW_READ["task"])
        if reread and ws.step_state("skeleton") in ("done", "outdated"):
            # The two steps are marked as waiting in status.json, not only in the
            # queue, which a restart empties: until they have run again the recording
            # is not ready, so its old results stay out of comparisons and notes. The
            # run is queued even while this recording is being analyzed, since that
            # analysis may have read the review before this change.
            ws.invalidate_from("task")
            jobs.add(entry, force_from="task", only=("task", "measures"))
            queued = True
        else:
            # Not analyzed as far as the skeleton: an analysis that is under way or
            # waiting reads the review when it reaches the task step; otherwise the
            # review is read when the recording is analyzed.
            queued = reread and jobs.is_busy(entry.patient, entry.id)
        return {"saved": True, "review": stored, "analysis_queued": queued}

    @app.post("/api/recordings/{patient}/{recording}/process")
    def process_one(patient: str, recording: str, body: ProcessRequest | None = None) -> dict:
        settings = load_settings()
        entry = data_folders.entry(settings, patient, recording)
        ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
        return {"queued": jobs.add(entry, force_from=redo_from(ws, body.from_step if body else None))}

    @app.post("/api/patients/{patient}/process")
    def process_patient(patient: str) -> dict:
        settings = load_settings()
        found = data_folders.patients(settings).get(patient)
        if found is None:
            raise HTTPException(404, "No such patient folder.")
        queued = 0
        for entry in found.recordings:
            ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
            state, start = recording_state(ws, jobs.is_busy(patient, entry.id), settings)[0], redo_from(ws, None)
            if state in ("waiting", "outdated", "failed") or (state == "ready" and start):
                queued += jobs.add(entry, force_from=start)
        return {"queued": queued}

    @app.get("/api/jobs")
    def job_state() -> dict:
        return jobs.snapshot()

    def load_results(settings: Settings, patient: str, recordings: list[str]) -> list[dict]:
        """The results of these recordings, for a comparison or a note.

        A result is used only when its analysis is complete, made by the current
        code with the reference camera Settings now names, and built from the
        clinician's corrections as they are now. Otherwise
        the request is refused (409) with a sentence for each such recording that
        says why and what to do.
        """
        results, problems = [], []
        entries = [data_folders.entry(settings, patient, recording) for recording in recordings]
        # Each is named by its date and time, with just enough detail to tell the selected ones apart.
        for entry, when in zip(entries, report.recording_times([found.to_dict() for found in entries])):
            ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
            state, _ = recording_state(ws, jobs.is_busy(entry.patient, entry.id), settings)
            result = read_json(ws.path("result.json"))
            if state == "outdated" and older_than_settings(ws, settings) and all(ws.step_state(step) == "done" for step in STEPS):
                problems.append(OTHER_REFERENCE.format(when=when))
            elif state != "ready":
                problems.append(NOT_READY[state].format(when=when))
            elif result is None:
                problems.append(f"The recording of {when} has not been analyzed yet.")
            elif older_than_review(ws):
                # Saving a correction in the app marks the steps that read it as
                # waiting, so here the review was changed some other way, or the save was interrupted.
                problems.append(f"The results of the recording of {when} were computed before the latest change to its test, "
                                "hand, trial times or penalties; have the test read again.")
            else:
                # The review as it is now: a note or an exclusion saved since the
                # analysis ran is not in the stored result.
                result["review"] = ws.review()
                results.append(name_cameras(result, settings.camera_names))
        if problems:
            raise HTTPException(409, " ".join(problems))
        return results

    @app.post("/api/compare")
    def compare_recordings(selection: Selection) -> dict:
        return compare.compare(load_results(load_settings(), selection.patient, selection.recordings))

    @app.post("/api/report")
    def build_report(selection: Selection) -> dict:
        settings = load_settings()
        return report.build(load_results(settings, selection.patient, selection.recordings), settings, with_prose=selection.prose,
                            form=selection.format, rom=selection.rom)

    @app.post("/api/ask")
    def ask(question: Question) -> dict:
        """The question box of the earlier note page, which promises that the question is not sent to the language
        model. It stays unchanged for as long as that page exists; the chat below replaces it."""
        settings = load_settings()
        return report.answer(question.question, load_results(settings, question.patient, question.recordings), settings)

    def patient_file(settings: Settings, patient: str, kind: str) -> Path:
        """The file that holds what the clinician wrote about a patient, by kind, in the patient's folder of the results library."""
        found = data_folders.patients(settings).get(patient)
        if found is None:
            raise HTTPException(404, "No such patient folder.")
        # Patient folders whose names differ only in letter case, or in characters
        # that safe_name replaces, share one library folder; the hash of the exact
        # name gives each patient files of their own, as recording_id does for the
        # results.
        digest = hashlib.sha1(found.id.encode()).hexdigest()[:6]
        return settings.library / safe_name(found.id) / f"{kind}-{digest}.json"

    @app.post("/api/chat")
    def ask_in_chat(question: ChatQuestion) -> dict:
        settings = load_settings()
        path = patient_file(settings, question.patient, "chat")
        reply = chat.respond(question.question, load_results(settings, question.patient, question.recordings), settings,
                             [turn.model_dump() for turn in question.history])
        chat.remember(path, question.question, question.recordings, reply)
        return reply

    @app.get("/api/patients/{patient}/chat")
    def get_chat(patient: str) -> dict:
        return chat.thread(patient_file(load_settings(), patient, "chat"))

    @app.delete("/api/patients/{patient}/chat")
    def delete_chat(patient: str) -> dict:
        return chat.forget(patient_file(load_settings(), patient, "chat"))

    # Held while the file of a patient's notes or reports is read, changed and written back.
    patient_files = threading.Lock()

    @app.get("/api/patients/{patient}/reports")
    def get_reports(patient: str) -> dict:
        return read_json(patient_file(load_settings(), patient, "reports"), {}) or {}

    @app.put("/api/patients/{patient}/reports")
    def put_report(patient: str, body: EditedReport) -> dict:
        """Keep a report as the clinician left it, for one format and one set of recordings; empty text removes it."""
        settings = load_settings()
        path = patient_file(settings, patient, "reports")
        for recording in body.recordings:
            data_folders.entry(settings, patient, recording)  # 404 for a recording that is not this patient's
        recordings = sorted(set(body.recordings))
        key = " ".join([body.format, *recordings])
        with patient_files:
            stored = read_json(path, {}) or {}
            if body.text.strip():
                stored.pop(key, None)
                # Room is made by dropping the oldest texts the clinician did not change, since the software can write those
                # again. A text the clinician edited is never dropped to make room.
                unedited = sorted((name for name, entry in stored.items() if not entry.get("edited")), key=lambda name: stored[name].get("updated") or "")
                while len(stored) >= MAX_REPORTS and unedited:
                    del stored[unedited.pop(0)]
                if len(stored) >= MAX_REPORTS:
                    raise HTTPException(409, f"This patient already has {MAX_REPORTS} edited reports kept, which is the most that are stored. "
                                             "Remove one first: open its recordings and format on the Report tab and choose Generate again.")
                stored[key] = {"recordings": recordings, "format": body.format, "text": body.text, "edited": body.edited,
                               "reviewer": body.reviewer, "updated": datetime.now().isoformat(timespec="seconds")}
            else:
                stored.pop(key, None)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, stored)
        return stored

    def interpretations(settings: Settings, patient: str) -> tuple[Path, dict]:
        path = patient_file(settings, patient, "interpretations")
        return path, read_json(path, {}) or {}

    @app.get("/api/patients/{patient}/interpretations")
    def get_interpretations(patient: str) -> dict:
        return interpretations(load_settings(), patient)[1]

    @app.put("/api/patients/{patient}/interpretations")
    def put_interpretation(patient: str, body: Interpretation) -> dict:
        """Keep what the clinician wrote about a set of recordings; empty text removes it."""
        settings = load_settings()
        for recording in body.recordings:
            data_folders.entry(settings, patient, recording)  # 404 for a recording that is not this patient's
        key = " ".join(sorted(body.recordings))
        with patient_files:
            path, stored = interpretations(settings, patient)
            if body.text.strip():
                stored[key] = {"recordings": sorted(body.recordings), "text": body.text, "reviewer": body.reviewer,
                               "updated": datetime.now().isoformat(timespec="seconds")}
            else:
                stored.pop(key, None)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, stored)
        return stored

    @app.get("/api/settings")
    def get_settings() -> dict:
        return asdict(load_settings())

    @app.put("/api/settings")
    def put_settings(body: dict) -> dict:
        try:
            # A page loaded before an update may still send the settings in an earlier form.
            settings = Settings(**SettingsBody.model_validate(migrate_settings(body)[0]).model_dump())
        except ValidationError as error:
            # A value of the wrong type is refused with a sentence, like a bad value of the right type below.
            raise HTTPException(422, " ".join(dict.fromkeys(SETTING_KINDS.get(e["loc"][0], f"There is no setting called {e['loc'][0]}.")
                                                         for e in error.errors()))) from None
        problems = settings_problems(settings)
        if problems:
            raise HTTPException(422, " ".join(problems))
        save_settings(settings)
        data_folders.patients(settings, fresh=True)
        return asdict(settings)

    @app.get("/api/system")
    def system() -> dict:
        settings = load_settings()
        models = hand_models(settings)
        library_folder = settings.library
        nearest = library_folder
        while not nearest.exists() and nearest.parent != nearest:
            nearest = nearest.parent
        return {
            "version": VERSION,
            "tests": list(TASKS),
            # Serial numbers of the cameras found in the recordings, for the Settings
            # page, where one can be chosen as the reference and each can be named.
            "cameras": sorted({serial for patient in data_folders.patients(settings).values() for r in patient.recordings for serial in r.cameras}),
            # How settings.json was read, where the user should know (config.settings_notes).
            "settings_notes": settings_notes(),
            "models_missing": missing_model_files(settings.models, models),
            "data_folders": [{"path": str(p), "exists": p.is_dir()} for p in settings.data_roots()],
            "library": {"path": str(library_folder), "writable": os.access(nearest, os.W_OK)},
            "language_model": report.model_status(settings),
            "can_quit": on_quit is not None,
        }

    def models_state(settings: Settings) -> dict:
        needed = hand_models(settings)
        return {
            "folder": str(settings.models),
            "missing": missing_model_files(settings.models, needed),
            "files": [{"name": f.name, "megabytes": f.megabytes, "terms": f.terms, "present": (settings.models / f.name).is_file()}
                      for f in MODEL_FILES if f.model in needed],
            "download": model_fetch.snapshot(),
        }

    @app.get("/api/models")
    def models() -> dict:
        return models_state(load_settings())

    # Held while model files are copied from a folder, or while a download is being
    # started: two of them at once would write the same files.
    model_files_busy = threading.Lock()
    copying_refused = "The model files are being copied; wait until that is done."

    @app.post("/api/models/download")
    def download_models() -> dict:
        """Fetch the model files from their publishers, the one thing the app does on the internet, and only when asked."""
        settings = load_settings()
        if not model_files_busy.acquire(blocking=False):
            raise HTTPException(409, copying_refused)
        try:
            if not model_fetch.start(settings.models, hand_models(settings)):
                raise HTTPException(409, "The model files are already being downloaded.")
        finally:
            model_files_busy.release()
        return models_state(settings)

    @app.post("/api/models/copy")
    def copy_model_files(source: ModelSource) -> dict:
        settings = load_settings()
        folder = Path(source.folder.strip()).expanduser()
        if not folder.is_absolute():
            raise HTTPException(422, f"The folder must be a full path, such as /Volumes/USB/models or E:\\models, not '{source.folder}'.")
        if not model_files_busy.acquire(blocking=False):
            raise HTTPException(409, copying_refused)
        try:
            if model_fetch.snapshot()["state"] == "running":
                raise HTTPException(409, "The model files are being downloaded; wait until that is done.")
            problems = copy_models(folder, settings.models, hand_models(settings))
        finally:
            model_files_busy.release()
        if problems:
            raise HTTPException(422, " ".join(problems))
        return models_state(settings)

    if on_quit is not None:
        @app.get("/api/app")
        def identity() -> dict:
            """Lets a second start of the installed app find this one, instead of starting another server."""
            return {"name": APP_NAME, "version": VERSION, "pid": os.getpid()}

        @app.post("/api/quit")
        def quit_app(after: BackgroundTasks) -> dict:
            # After the answer has been sent, so that the page learns that the app is stopping.
            after.add_task(on_quit)
            return {"quitting": True}

    app.mount("/", StaticFiles(directory=WEBAPP, html=True), name="webapp")
    return app
