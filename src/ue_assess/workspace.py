"""Where the results for one recording are kept, and what state each step is in.

Nothing is ever written next to the raw recordings. Each recording gets its own
folder in the library::

    <library>/<patient>/<recording id>/
        status.json            state of every analysis step
        video_<serial>.mp4     preview video per camera
        video_<serial>.json    time of each picture of that video on the recording's timeline
        hands_<serial>.npz     2D hand detections per camera
        calibration.json       camera poses for this recording
        skeleton.npz           3D hand trajectories
        task.json              apparatus position, events, trial timing
        measures.json          every measure with its status and reasons
        result.json            everything the app shows for this recording
        skeleton.f32, skeleton_quality.u8, overlay_<serial>.f32
                               per-frame hand data for the app's 3D view and video
                               overlays (format in ue_assess.results)
        review.json            what the clinician entered or corrected

``review.json`` is the one file the analysis never overwrites: it holds the
clinician's work, and re-running the analysis must not lose it. The analysis only
moves the times in it onto the new timeline when the reference camera changes
(``pipeline.move_review_times``).
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

# Analysis steps in the order they run. Each later step reads what earlier ones wrote.
STEPS = ("video", "hands", "calibration", "skeleton", "task", "measures")

# Bump a step's number whenever its code changes in a way that alters its output.
# Results written by an older number are treated as out of date and recomputed, and
# so is every step after it.
STEP_VERSION = {"video": 1, "hands": 2, "calibration": 5, "skeleton": 5, "task": 5, "measures": 7}


def safe_name(name: str) -> str:
    """A folder name that is safe on macOS, Windows and exFAT drives."""
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name).strip(" .")
    return cleaned or "_"


# On Windows a file cannot be replaced while another thread has it open for reading:
# the attempt fails with PermissionError. The server holds status.json open for a few
# milliseconds each time it answers the app's polls, so the replace is retried this
# many times, this far apart, before the error is passed on. On other systems the
# error means the folder cannot be written, and the retries cost half a second.
REPLACE_TRIES = 20
REPLACE_WAIT_S = 0.025


def replace_file(tmp: Path, path: Path) -> None:
    """Atomically replace ``path`` with the finished file ``tmp``, retrying while a reader holds ``path`` open."""
    for attempt in range(REPLACE_TRIES):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == REPLACE_TRIES - 1:
                raise
            time.sleep(REPLACE_WAIT_S)


def write_json(path: Path, data: dict) -> None:
    """Write JSON so that readers never see a half-written file."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, allow_nan=False))
    replace_file(tmp, path)


def read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


@dataclass
class Workspace:
    """Result folder of one recording."""

    folder: Path

    @classmethod
    def for_recording(cls, library: Path, patient: str, recording_id: str) -> "Workspace":
        return cls(library / safe_name(patient) / safe_name(recording_id))

    def path(self, name: str) -> Path:
        return self.folder / name

    def hands(self, serial: str) -> Path:
        return self.folder / f"hands_{serial}.npz"

    def video(self, serial: str) -> Path:
        return self.folder / f"video_{serial}.mp4"

    @property
    def status_path(self) -> Path:
        return self.folder / "status.json"

    def status(self) -> dict:
        return read_json(self.status_path, {}) or {}

    def step_state(self, step: str) -> str:
        """'done', 'failed', 'running', 'outdated' or 'waiting'."""
        entry = self.status().get(step)
        if not entry:
            return "waiting"
        if entry["state"] == "done" and entry.get("version") != STEP_VERSION[step]:
            return "outdated"
        return entry["state"]

    def mark(self, step: str, state: str, message: str = "", progress: float | None = None, **extra) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        status = self.status()
        entry = {"state": state, "version": STEP_VERSION[step], "message": message, "updated": time.time(), **extra}
        if progress is not None:
            entry["progress"] = round(float(progress), 3)
        status[step] = entry
        write_json(self.status_path, status)

    def invalidate_from(self, step: str) -> None:
        """Forget this step and every later one, so they run again."""
        status = self.status()
        for later in STEPS[STEPS.index(step):]:
            status.pop(later, None)
        self.folder.mkdir(parents=True, exist_ok=True)
        write_json(self.status_path, status)

    def review(self) -> dict:
        return read_json(self.path("review.json"), {}) or {}

    def save_review(self, review: dict) -> None:
        with _REVIEW_LOCK:
            self.folder.mkdir(parents=True, exist_ok=True)
            write_json(self.path("review.json"), review)

    def update_review(self, change: Callable[[dict], dict | None]) -> tuple[dict, dict]:
        """Read the review, change it and store it under one lock. Returns the review before and after.

        ``change`` receives the stored review and returns the new one, or None to
        leave it unchanged. No other change made in this process, by the app or by
        the analysis, can come between the read and the write.
        """
        with _REVIEW_LOCK:
            before = self.review()
            after = change(before)
            if after is None:
                return before, before
            self.save_review(after)
            return before, after


# Held while a review is read, changed and written back (Workspace.update_review),
# so that a change saved from the app and one made by the analysis running in the
# background cannot undo each other. Reentrant, since saving takes it as well.
_REVIEW_LOCK = threading.RLock()
