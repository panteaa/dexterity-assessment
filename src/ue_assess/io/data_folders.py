"""Find patients and their recordings under the data folders.

Expected layout, one folder level per line::

    <data folder>/
        <patient name or number>/
            <test>/                      e.g. "9HPT", "Box and Blocks", "FDT"
                <recording>/             one attempt, e.g. recording_20261124_123254
                    <camera serial>/     raw frames, see ue_assess.io.recording

The scan is forgiving about the middle of that path: a recording may sit directly in
the patient folder or up to three levels deeper (``MAX_DEPTH``; a visit-date folder,
say). Whatever folders lie between the patient and the recording are kept as a hint
for which test it is. If none of them names a test, the recording folder's own name
is tried. The hint is only a starting point that the video analysis and the
clinician can overrule.

Where the optional reader for a second folder layout is installed
(``recording.other_layout``), its folders are listed as recordings too, each with
its one camera, and what the folder's own name says is added to the hints.

Scanning reads folder listings and the two ends of each timestamp file.
It never opens images and never writes into the data folders.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ue_assess.io.recording import camera_folders, is_recording, other_layout, started_from_folder_name, subfolders

# How far below a patient folder a recording may be. Deep enough for
# patient/test/visit/recording, shallow enough that pointing the app at a whole
# drive by mistake does not crawl it for minutes.
MAX_DEPTH = 4

# The tests a recording can be, as registered in ue_assess.tasks.MODULES. Written out
# here because scanning the data folders must not load the analysis.
TASKS = ("9HPT", "BBT", "FDT")

# Epoch milliseconds from a real clock are far larger than a camera's own uptime
# counter; anything later than September 2001 is taken as wall-clock time.
WALL_CLOCK_MS = 1.0e12

# Folder-name spellings seen for each test, matched as whole words against the
# lower-cased name with punctuation turned into spaces. Whole words matter: glued
# together, "left trial" contains "ftt" and "Webb trial" contains "bbt".
_TASK_PATTERNS = {
    "9HPT": re.compile(r"\b(9 ?hpt?|nhpt|(9|nine) ?hole( ?peg)?( ?test)?|9 ?pegs?)\b"),
    "BBT": re.compile(r"\b(bbt|bb|bnb|b ?& ?b|box ?(and|n|&)? ?blocks?( ?test)?|blocks)\b"),
    "FDT": re.compile(r"\b(fdt|ftt|functional ?dexterity( ?test)?|dexterity ?test)\b"),
}


def task_from_name(name: str) -> str | None:
    """Guess the test from a folder name; None when the name says nothing clear."""
    words = re.sub(r"[^a-z0-9&]+", " ", name.lower()).strip()
    hits = [task for task, pattern in _TASK_PATTERNS.items() if pattern.search(words)]
    return hits[0] if len(hits) == 1 else None


@dataclass(frozen=True)
class RecordingEntry:
    """One recording found in the data folders, before any analysis."""

    id: str
    patient: str
    folder: Path
    name: str
    cameras: tuple[str, ...]
    started_at: datetime | None
    duration_s: float | None
    task_hint: str | None
    path_hint: str

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "patient": self.patient,
            "folder": str(self.folder),
            "name": self.name,
            "cameras": list(self.cameras),
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "duration_s": self.duration_s,
            "task_hint": self.task_hint,
            "path_hint": self.path_hint,
        }


@dataclass
class Patient:
    """A patient folder and the recordings found inside it, oldest first."""

    id: str
    folders: list[Path] = field(default_factory=list)
    recordings: list[RecordingEntry] = field(default_factory=list)


def recording_id(patient: str, folder: Path, patient_folder: Path, first_ms: float | None) -> str:
    """Stable id for a recording: its folder name plus a short hash that sets it apart.

    The hash covers the patient's name, the path below the patient folder and the
    time stamp of the first frame. The path separates two attempts recorded in the
    same second under different test folders; the time stamp separates recordings
    that sit at the same path under two data folders (two drives, say, each with a
    "P1/9HPT/right_1"). None of them changes when the data folder is moved, so the
    id, and with it the folder that holds the results, stays the same.
    """
    relative = folder.relative_to(patient_folder).as_posix()
    stamp = "" if first_ms is None else f"/{first_ms:.0f}"
    digest = hashlib.sha1(f"{patient}/{relative}{stamp}".encode()).hexdigest()[:6]
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", folder.name)
    return f"{safe}-{digest}"


def scan_data_folders(roots: list[str | Path]) -> list[Patient]:
    """List every patient under the given data folders, with their recordings.

    Patients are sorted by name (numbers in natural order, so P2 comes before P10).
    A patient folder that appears under two data folders is treated as one patient.
    """
    patients: dict[str, Patient] = {}
    for root in map(Path, roots):
        if not root.is_dir():
            continue
        for patient_folder in subfolders(root):
            if is_recording(patient_folder):
                # Recordings dropped straight into the data folder have no patient
                # folder around them. Group them under the data folder's own name.
                _add(patients, root.name, root, [patient_folder])
            else:
                _add(patients, patient_folder.name, patient_folder, _find_recordings(patient_folder, MAX_DEPTH))
    for patient in patients.values():
        patient.recordings.sort(key=lambda r: (r.started_at or datetime.max, r.name))
    return sorted(patients.values(), key=lambda p: _natural_key(p.id))


def _add(patients: dict[str, Patient], name: str, patient_folder: Path, recording_folders: list[Path]) -> None:
    patient = patients.setdefault(name, Patient(id=name))
    if patient_folder not in patient.folders:
        patient.folders.append(patient_folder)
    known = {r.folder for r in patient.recordings}
    for folder in recording_folders:
        if folder not in known:
            patient.recordings.append(_describe(name, folder, patient_folder))


def _find_recordings(folder: Path, depth: int) -> list[Path]:
    found: list[Path] = []
    for child in subfolders(folder):
        if is_recording(child):
            found.append(child)
        elif depth > 1:
            found.extend(_find_recordings(child, depth - 1))
    return found


def _describe(patient: str, folder: Path, patient_folder: Path) -> RecordingEntry:
    between = folder.relative_to(patient_folder).parts[:-1]
    first, last = None, None
    legacy = other_layout()
    if legacy and legacy.is_legacy_export(folder):
        cameras = (legacy.SERIAL,)
        first, last = legacy.time_span_ms(folder) or (None, None)
        # What the folder name says about the recording is shown with it.
        # The analysis makes no use of it.
        path_hint = "/".join(filter(None, (*between, legacy.posture_from_name(folder.name))))
    else:
        cameras = tuple(c.name for c in camera_folders(folder))
        spans = [span for serial in cameras if (span := _time_span_ms(folder / serial / "timestamps.csv"))]
        if spans and all(start > WALL_CLOCK_MS for start, _ in spans):
            first, last = min(start for start, _ in spans), max(end for _, end in spans)
        elif spans:
            # Each camera counts from its own start: their time stamps cannot be
            # compared, but each camera's own span is still a length of time.
            first, last = max(spans, key=lambda span: span[1] - span[0])
        path_hint = "/".join(between)

    if first is not None and first > WALL_CLOCK_MS:
        started_at = datetime.fromtimestamp(first / 1000.0)
    else:
        started_at = started_from_folder_name(folder.name)
    duration = (last - first) / 1000.0 if first is not None and last is not None else None

    hint = None
    for part in between:
        hint = task_from_name(part) or hint
    hint = hint or task_from_name(folder.name)
    return RecordingEntry(
        id=recording_id(patient, folder, patient_folder, first),
        patient=patient,
        folder=folder,
        name=folder.name,
        cameras=cameras,
        started_at=started_at,
        duration_s=duration,
        task_hint=hint,
        path_hint=path_hint,
    )


def _time_span_ms(csv_path: Path) -> tuple[float, float] | None:
    """First and last timestamp of a timestamps.csv without reading the whole file."""
    try:
        with open(csv_path, "rb") as f:
            header = f.readline().decode().strip().split(",")
            first = f.readline().decode().strip().split(",")
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 400))
            tail = f.read().decode(errors="ignore").strip().splitlines()
        column = header.index("ts_ms") if "ts_ms" in header else 1
        # A recorder stopped in mid-write leaves a last row with fields missing. The
        # reader ignores that row (open_recording), so the span ends at the row
        # before it. Only the last row can be cut, so a complete row is always within
        # the tail of four or so rows.
        last = next((fields for line in reversed(tail) if len(fields := line.strip().split(",")) == len(header) and all(fields)), None)
        if last is None:
            return None
        return float(first[column]), float(last[column])
    except (OSError, ValueError, IndexError):
        return None


def _natural_key(text: str) -> list:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", text)]
