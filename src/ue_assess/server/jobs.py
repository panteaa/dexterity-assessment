"""A one-at-a-time queue for analyzing recordings from the web app.

Analyzing a recording keeps most of the laptop's cores busy for minutes, so the
server runs one recording at a time on a single background thread and lets the app
poll for progress. The queue lives in memory: after a restart, anything unfinished
shows as waiting again and can be re-queued, and finished steps are not repeated.
"""

from __future__ import annotations

import logging
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field

from ue_assess.config import Settings
from ue_assess.io.data_folders import RecordingEntry
from ue_assess.pipeline import StepFailed, plain_failure, process_recording, technical
from ue_assess.workspace import STEPS

log = logging.getLogger("ue_assess.jobs")


@dataclass
class Job:
    entry: RecordingEntry
    force_from: str | None = None
    # The steps this run is limited to; None brings every step up to date.
    only: tuple[str, ...] | None = None
    step: str = ""
    progress: float = 0.0

    @property
    def key(self) -> tuple[str, str]:
        return (self.entry.patient, self.entry.id)

    def to_dict(self) -> dict:
        return {"patient": self.entry.patient, "recording": self.entry.id, "step": self.step, "progress": round(self.progress, 3)}


@dataclass
class JobQueue:
    settings: Callable[[], Settings]
    queued: deque[Job] = field(default_factory=deque)
    running: Job | None = None
    recent: deque[dict] = field(default_factory=lambda: deque(maxlen=20))

    def __post_init__(self) -> None:
        self._lock = threading.Lock()
        self._wake = threading.Event()
        threading.Thread(target=self._work, name="analysis", daemon=True).start()

    def add(self, entry: RecordingEntry, force_from: str | None = None, only: tuple[str, ...] | None = None) -> bool:
        """Queue a recording; False when the request adds no job of its own.

        A request for the recording that is running is dropped unless it asks for
        steps to be redone. That happens when a correction is saved during the run:
        the run may have read the review too early, so the correction gets a run of
        its own afterward. A request for a recording that is already waiting is
        merged into that job.
        """
        job = Job(entry, force_from, only)
        with self._lock:
            if self.running and self.running.key == job.key and force_from is None:
                return False
            for waiting in self.queued:
                if waiting.key == job.key:
                    # A later request may ask for more: keep the earliest step to redo
                    # from, and run every step either request wanted.
                    waiting.force_from = _earlier(waiting.force_from, force_from)
                    waiting.only = None if None in (waiting.only, only) else tuple(s for s in STEPS if s in waiting.only + only)
                    return False
            self.queued.append(job)
        self._wake.set()
        return True

    def drop_waiting(self) -> int:
        """Drop the recordings waiting their turn, leaving the one being analyzed; returns how many were dropped."""
        with self._lock:
            dropped = len(self.queued)
            self.queued.clear()
        return dropped

    def is_busy(self, patient: str, recording: str) -> bool:
        with self._lock:
            if self.running and self.running.key == (patient, recording):
                return True
            return any(j.key == (patient, recording) for j in self.queued)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "running": self.running.to_dict() if self.running else None,
                "queued": [{"patient": j.entry.patient, "recording": j.entry.id} for j in self.queued],
                "recent": list(self.recent),
            }

    def _work(self) -> None:
        while True:
            self._wake.wait()
            with self._lock:
                if not self.queued:
                    self._wake.clear()
                    continue
                job = self.queued.popleft()
                self.running = job

            def report(step: str, fraction: float, job: Job = job) -> None:
                job.step, job.progress = step, fraction

            try:
                # A recording that a finished calibration sends back to calibration
                # (pipeline.reopen_borrowers) is queued to be analyzed again.
                process_recording(job.entry, self.settings(), force_from=job.force_from, progress=report, only=job.only,
                                  on_reopen=self.add)
                outcome = {"ok": True, "message": "analyzed"}
            except StepFailed as exc:
                outcome = {"ok": False, "message": str(exc)}
            except Exception as exc:  # a crash in one recording must not stop the queue
                log.exception("the analysis of %s stopped outside its steps", job.entry.id)
                outcome = {"ok": False, "message": plain_failure(exc), "technical": technical(exc)}
            with self._lock:
                self.recent.appendleft({"patient": job.entry.patient, "recording": job.entry.id, **outcome})
                self.running = None


def _earlier(a: str | None, b: str | None) -> str | None:
    """Of two 'redo from this step' requests, the one that redoes more."""
    if a is None:
        return b
    if b is None:
        return a
    return a if STEPS.index(a) <= STEPS.index(b) else b
