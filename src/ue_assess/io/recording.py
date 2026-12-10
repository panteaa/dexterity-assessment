"""Read one recording made with RealSense cameras.

A recording is a folder holding one sub-folder per camera, named by the camera's
serial number::

    recording_20261124_123254/
        900000000002/
            calibration.json   factory intrinsics and depth-to-color extrinsics
            timestamps.csv     one row per saved color/depth pair
            color_000000.jpg   color image
            depth_000000.png   16-bit depth image, in units of depth_scale_m
        900000000001/
            ...

The recording program (docs/recording-setup.md gives the layout it must write) saves
a color/depth pair whenever *either* stream delivers a new frame.
Color and depth are not synchronized inside the camera, so roughly one row in eight
repeats the previous color image or the previous depth image. This module collapses
those repeats: each stream is exposed as its own list of distinct frames, each with
its own timestamp.

A reader for another folder layout can be installed beside this module as
``ue_assess.io.legacy`` (see ``other_layout``). It fills the same ``Recording`` and
``Camera`` classes, and ``open_recording`` then recognizes both kinds of folder.

Nothing here writes to the recording folder. Raw data is treated as read-only.
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from ue_assess.geometry.camera import CameraCalibration

# Clock domains in which timestamps from different cameras can be compared directly.
# "system_time" is the host clock at frame arrival; "global_time" is librealsense's
# drift-corrected mapping of the camera clock onto the host clock.
_SHARED_CLOCKS = {"system_time", "global_time"}

# Recording folders are named recording_YYYYMMDD_HHMMSS (docs/recording-setup.md).
_FOLDER_STAMP = re.compile(r"(\d{8})[_-](\d{6})")


def complete_jpeg(data: bytes) -> bool:
    """Whether a JPEG file ends with its end-of-image marker (FF D9), after any zero bytes padding it.

    A file cut off part-way through still decodes, to a picture filled with gray below
    the cut (OpenCV warns "Premature end of JPEG file"), which is not what the camera
    saw.
    """
    return data.rstrip(b"\x00").endswith(b"\xff\xd9")


def started_from_folder_name(name: str) -> datetime | None:
    """When a recording started, as written into its folder name; None if the name does not say."""
    m = _FOLDER_STAMP.search(name)
    try:
        return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S") if m else None
    except ValueError:
        return None  # digits in the name that are not a date


class RecordingError(Exception):
    """The folder is not a readable recording."""


@dataclass(frozen=True)
class Gap:
    """A stretch of one of a camera's streams without a frame, longer than the camera's frame period.

    ``start`` and ``end`` are the times of the frames on either side (seconds on the
    recording's timeline) in the ``kind`` stream ("color" or "depth"). ``lost`` is the
    number of frames that should have come between them and never reached the disk.
    ``counted`` is True where the camera's frame counter gives that number; otherwise
    it is an approximation: what the frame rate would have produced in that time,
    minus what arrived. A reader of another layout can also report a gap that lost
    no frames, when its frames only arrived late.
    """

    kind: str
    start: float
    end: float
    lost: int
    counted: bool = True


@dataclass
class Camera:
    """One camera's color and depth streams.

    ``color_time`` and ``depth_time`` are in seconds on the recording's timeline.
    Its zero is the first frame of any camera when the cameras share a clock;
    otherwise each camera counts from its own first frame (``open_recording``).
    ``color_file``
    and ``depth_file`` give the number in the image file name for each distinct
    frame, and ``color_name`` and ``depth_name`` are the patterns that turn that
    number into a file name below ``folder``. The defaults are the names of the
    layout in docs/recording-setup.md. ``issues`` are remarks on the camera's files
    for the whole recording. ``gaps`` are where frames were lost or came late. Gaps
    that lost frames are reported by ``pipeline.image_problems``, the others by
    ``results.assemble``.
    """

    serial: str
    folder: Path
    calibration: CameraCalibration
    color_time: np.ndarray
    color_file: np.ndarray
    depth_time: np.ndarray
    depth_file: np.ndarray
    issues: list[str] = field(default_factory=list)
    gaps: list[Gap] = field(default_factory=list)
    color_name: str = "color_{:06d}.jpg"
    depth_name: str = "depth_{:06d}.png"

    @property
    def n_color(self) -> int:
        return len(self.color_time)

    @property
    def n_depth(self) -> int:
        return len(self.depth_time)

    @property
    def fps(self) -> float:
        """Color frame rate, from the median spacing of distinct frames."""
        if self.n_color < 2:
            return float("nan")
        return float(1.0 / np.median(np.diff(self.color_time)))

    def color_path(self, i: int) -> Path:
        return self.folder / self.color_name.format(int(self.color_file[i]))

    def depth_path(self, i: int) -> Path:
        return self.folder / self.depth_name.format(int(self.depth_file[i]))

    def read_color(self, i: int) -> np.ndarray:
        """Return color frame ``i`` as a BGR uint8 image; a JPEG file that was cut off is refused (``complete_jpeg``)."""
        path = self.color_path(i)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise RecordingError(f"cannot read {path}") from exc
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if complete_jpeg(data) else None
        if image is None:
            raise RecordingError(f"cannot read {path}")
        return image

    def read_depth(self, i: int) -> np.ndarray:
        """Return depth frame ``i`` as the raw uint16 image."""
        image = cv2.imread(str(self.depth_path(i)), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint16:
            raise RecordingError(f"cannot read {self.depth_path(i)} as 16-bit depth")
        return image

    def depth_index_at(self, t: float) -> tuple[int, float]:
        """Depth frame closest in time to ``t`` and its time minus ``t``, in seconds. Of two equally close, the earlier."""
        j = int(np.searchsorted(self.depth_time, t))
        j = min(max(j, 0), self.n_depth - 1)
        if j > 0 and abs(self.depth_time[j - 1] - t) <= abs(self.depth_time[j] - t):
            j -= 1
        return j, float(self.depth_time[j] - t)


@dataclass
class Recording:
    """All cameras of one recording on a common timeline.

    ``left_out`` names the cameras that were recorded but are left out of the
    analysis, each with the reason (``leaving_out``).
    """

    folder: Path
    cameras: dict[str, Camera]
    clock_shared: bool
    issues: list[str] = field(default_factory=list)
    left_out: dict[str, str] = field(default_factory=dict)

    def leaving_out(self, why: dict[str, str]) -> "Recording":
        """The recording without the cameras named in ``why``, which maps each to the reason it is left out.

        The timeline stays the recording's own: no time is shifted.
        """
        if not why:
            return self
        return replace(self, cameras={s: c for s, c in self.cameras.items() if s not in why}, left_out={**self.left_out, **why})

    @property
    def duration(self) -> float:
        """Seconds from the first to the last color frame of any camera."""
        ends = [c.color_time[-1] for c in self.cameras.values() if c.n_color]
        starts = [c.color_time[0] for c in self.cameras.values() if c.n_color]
        return float(max(ends) - min(starts)) if ends else 0.0

    @property
    def overlap(self) -> tuple[float, float]:
        """Time span during which every camera was delivering color frames."""
        starts = [c.color_time[0] for c in self.cameras.values() if c.n_color]
        ends = [c.color_time[-1] for c in self.cameras.values() if c.n_color]
        if not starts:
            return (0.0, 0.0)
        return (float(max(starts)), float(min(ends)))


def subfolders(folder: Path) -> list[Path]:
    """Visible sub-folders, sorted by name; none if the folder cannot be listed.

    Names that start with '.', '_' or '$' are skipped: hidden entries, the '._'
    companions macOS leaves on exFAT drives, and system folders such as
    '$RECYCLE.BIN'.
    """
    try:
        return sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith((".", "_", "$")))
    except OSError:
        return []


def camera_folders(folder: Path) -> list[Path]:
    """The camera sub-folders of a recording: those holding a timestamps.csv and a calibration.json."""
    return [d for d in subfolders(folder) if (d / "timestamps.csv").is_file() and (d / "calibration.json").is_file()]


def other_layout():
    """The optional reader for a second folder layout, or None where it is not installed.

    The module is not needed for recordings made with the recorder of this project.
    It is imported here, not at the top, because it builds on the classes above.
    """
    try:
        from ue_assess.io import legacy
    except ImportError:
        return None
    return legacy


def is_recording(folder: Path) -> bool:
    """Whether a folder looks like a recording, judged from folder listings alone (the data folder scan uses it)."""
    other = other_layout()
    return bool(other and other.is_legacy_export(folder)) or bool(camera_folders(folder))


def missing_files_issue(count: int, kind: str, listed_in: str) -> str:
    """The remark shown in the app when image files named in a recording's table are not in its folder."""
    if count == 1:
        return f"1 {kind} image listed in {listed_in} is missing"
    return f"{count} {kind} images listed in {listed_in} are missing"


def open_recording(folder: str | Path) -> Recording:
    """Index a recording folder. Reads the timestamp tables, not the images.

    The one exception is a folder in the optional second layout (``other_layout``),
    which carries no calibration file: there the first image of each stream is read
    to make sure the reader's built-in calibration fits it.
    """
    other = other_layout()
    folder = Path(folder)
    if not folder.is_dir():
        raise RecordingError(f"{folder} is not a folder")
    if other and other.is_legacy_export(folder):
        return other.open_legacy_export(folder)
    camera_dirs = camera_folders(folder)
    if not camera_dirs:
        raise RecordingError(f"{folder} has no camera folders with timestamps.csv and calibration.json")

    raw = [_read_camera_table(d) for d in camera_dirs]
    clocks = {r["clock"] for r in raw}
    clock_shared = len(clocks) == 1 and clocks <= _SHARED_CLOCKS
    issues: list[str] = []

    if clock_shared:
        # Timestamps are epoch milliseconds on the recording computer's clock.
        t0 = min(min(r["color_ms"].min(), r["depth_ms"].min()) for r in raw) / 1000.0
        offsets = [t0] * len(raw)
    else:
        # Each camera counts from its own clock. Put every camera's first frame at
        # zero and let the calibration stage estimate the true offset from the scene.
        offsets = [min(r["color_ms"].min(), r["depth_ms"].min()) / 1000.0 for r in raw]
        if len(raw) > 1:
            issues.append(
                "The cameras did not share a clock (timestamp domain: "
                + ", ".join(sorted(clocks))
                + "). Their alignment in time has to be estimated from the video."
            )

    cameras: dict[str, Camera] = {}
    for d, r, off in zip(camera_dirs, raw, offsets):
        cameras[r["calibration"].serial or d.name] = Camera(
            serial=r["calibration"].serial or d.name,
            folder=d,
            calibration=r["calibration"],
            color_time=r["color_ms"] / 1000.0 - off,
            color_file=r["color_file"],
            depth_time=r["depth_ms"] / 1000.0 - off,
            depth_file=r["depth_file"],
            issues=r["issues"],
            gaps=[Gap(kind, start / 1000.0 - off, end / 1000.0 - off, lost) for kind, start, end, lost in r["gaps"]],
        )
    return Recording(folder=folder, cameras=cameras, clock_shared=clock_shared, issues=issues)


def _read_camera_table(folder: Path) -> dict:
    """Parse one camera's calibration and timestamp table into distinct frames."""
    try:
        calibration = CameraCalibration.from_dict(json.loads((folder / "calibration.json").read_text()))
    except (OSError, ValueError, KeyError) as exc:
        raise RecordingError(f"{folder / 'calibration.json'} is unreadable: {exc}") from exc

    with open(folder / "timestamps.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    issues: list[str] = []
    # A recorder stopped in mid-write leaves a last row with fields missing.
    if rows and (None in rows[-1].values() or "" in rows[-1].values()):
        rows.pop()
        issues.append("the last row of timestamps.csv is incomplete and was ignored")
    if not rows:
        raise RecordingError(f"{folder / 'timestamps.csv'} has no rows")

    def column(name: str, fallback: str | None = None) -> np.ndarray:
        key = name if name in rows[0] else fallback
        if key is None or key not in rows[0]:
            raise RecordingError(f"{folder / 'timestamps.csv'} lacks a '{name}' column")
        return np.array([float(r[key]) for r in rows])

    file_index = column("idx").astype(np.int64)
    color_ms = column("color_ts_ms", "ts_ms")
    depth_ms = column("depth_ts_ms", "ts_ms")
    # Frame counters identify repeats exactly. Older recorder versions may not log
    # them; an unchanged timestamp then marks a repeated image just as well.
    counted = {kind: f"{kind}_fn" in rows[0] for kind in ("color", "depth")}
    color_id = column("color_fn").astype(np.int64) if counted["color"] else color_ms
    depth_id = column("depth_fn").astype(np.int64) if counted["depth"] else depth_ms
    clock = (rows[0].get("ts_domain") or "unknown").strip().lower()

    present = {p.name for p in folder.iterdir()}
    streams, gaps = {}, []
    for kind, ids, ms, pattern in (
        ("color", color_id, color_ms, "color_{:06d}.jpg"),
        ("depth", depth_id, depth_ms, "depth_{:06d}.png"),
    ):
        first = np.ones(len(ids), dtype=bool)
        first[1:] = ids[1:] != ids[:-1]
        has_file = np.array([pattern.format(i) in present for i in file_index])
        missing = int((first & ~has_file).sum())
        if missing:
            issues.append(missing_files_issue(missing, kind, "timestamps.csv"))
        keep = first & has_file
        if not keep.any():
            raise RecordingError(f"{folder} has no readable {kind} frames")
        times = ms[keep]
        if np.any(np.diff(times) <= 0):
            issues.append(f"the time stamps of the {kind} images are not in increasing order")
        if counted[kind]:
            # A jump in the camera's own frame counter means frames never reached
            # disk. Counted over every listed frame, so that a frame whose file is
            # missing is not reported a second time as lost.
            listed, at = ids[first], ms[first]
            gaps += [(kind, float(at[j]), float(at[j + 1]), int(listed[j + 1] - listed[j] - 1)) for j in np.flatnonzero(np.diff(listed) > 1)]
        streams[kind] = (times, file_index[keep])

    return {
        "calibration": calibration,
        "color_ms": streams["color"][0],
        "color_file": streams["color"][1],
        "depth_ms": streams["depth"][0],
        "depth_file": streams["depth"][1],
        "clock": clock,
        "issues": issues,
        "gaps": gaps,  # (kind, time before and after in milliseconds, frames lost)
    }
