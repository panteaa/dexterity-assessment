"""Run the analysis of one recording, step by step.

Each step writes its output into the recording's workspace and records its state in
``status.json``. A step that is already done with the current code version is
skipped, so the pipeline can be re-run at any time and only does what is missing.
When a step fails, the failure is recorded with its message, the steps that depend
on it are left waiting, and the error is passed on to the caller; one bad recording
never stops a batch.
"""

from __future__ import annotations

import errno
import hashlib
import logging
import multiprocessing
import queue as queue_module
import traceback
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np

from ue_assess import measures, results, tasks
from ue_assess.config import Settings
from ue_assess.geometry.calibrate import FAIR, RigCalibration, calibrate_rig, check_relation, keep_one_camera
from ue_assess.io.data_folders import RecordingEntry, scan_data_folders
from ue_assess.io.recording import Camera, Gap, Recording, RecordingError, open_recording
from ue_assess.io.video import no_readable_image, write_preview_video
from ue_assess.model import Trial
from ue_assess.pose.download import missing_model_files
from ue_assess.pose.extract import Detections2D, extract_hands
from ue_assess.pose.fuse import TWO_VIEWS, Skeleton3D, build_skeleton
from ue_assess.tasks.scene import TableScene
from ue_assess.workspace import STEPS, Workspace, read_json, write_json

Progress = Callable[[str, float], None]


class StepFailed(Exception):
    """A step could not produce its result. The message is shown to the user."""


log = logging.getLogger("ue_assess.pipeline")

# The sentence shown to the clinician when a step stops on a known kind of error. The
# error's name and its own text are kept beside the sentence (``technical``) for
# troubleshooting; they are never shown as the sentence itself.
NO_WORKERS = ("The worker processes of the analysis could not start, or stopped before they had finished. Close other programs that "
              "are using much memory and try again; if it happens again, quit the app and open it again.")
DISK_FULL = ("There is no room left on the disk to write the results. Free some space on the drive that holds the results folder "
             "(Settings names it) and try again.")
NOT_READABLE = ("A file of the recording or of its results could not be read or written. Check that the drive with the recordings and "
                "the results is connected and that the folder can be opened, then try again.")
MODELS_UNUSABLE = ("The hand model files could not be loaded: one may be missing or damaged. Fetch or copy them again on the app's "
                   "Set up page (Settings, then 'Open the set-up page') and try again.")
OUT_OF_MEMORY = "The computer ran out of memory during the analysis. Close other programs and try again."
UNEXPECTED = "The analysis stopped on an error the software did not expect. Try again; if it happens again, the technical detail says where it stopped."
_MODEL_FILES = (".onnx", ".task", ".tflite")


def plain_failure(exc: BaseException) -> str:
    """Why a step failed, as a sentence for a clinician, by the kind of error it stopped on."""
    said = str(exc).lower()
    if isinstance(exc, MemoryError):
        return OUT_OF_MEMORY
    if isinstance(exc, OSError) and exc.errno in (errno.ENOSPC, errno.EDQUOT) or "no space left" in said:
        return DISK_FULL
    # Worker processes that were killed or never started: the pool reports itself broken,
    # and the queue they report through raises an end of file or a closed connection.
    if isinstance(exc, (BrokenProcessPool, EOFError, ConnectionError)) or "af_unix path too long" in said:
        return NO_WORKERS
    if type(exc).__module__.split(".")[0] == "onnxruntime" or any(ending in said for ending in _MODEL_FILES):
        return MODELS_UNUSABLE
    if isinstance(exc, (OSError, RecordingError)):
        return NOT_READABLE
    return UNEXPECTED


def technical(exc: BaseException) -> str:
    """The error as a programmer names it, for the hover help and the log."""
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def hand_models(settings: Settings) -> tuple[str, ...]:
    return ("mediapipe", "rtmpose") if settings.use_second_hand_model else ("mediapipe",)


def _video_worker(folder: str, serial: str, out_path: str) -> str:
    recording = open_recording(folder)
    write_preview_video(recording.cameras[serial], Path(out_path))
    return serial


def _hands_worker(folder: str, serial: str, models_folder: str, models: tuple[str, ...], stride: int, out_path: str, queue) -> str:
    recording = open_recording(folder)
    report = (lambda fraction: queue.put((serial, fraction))) if queue is not None else None
    detections = extract_hands(recording.cameras[serial], Path(models_folder), models, stride, report)
    detections.save(Path(out_path))
    return serial


def step_video(recording: Recording, ws: Workspace, settings: Settings, progress: Progress) -> str:
    with ProcessPoolExecutor(max_workers=len(recording.cameras), mp_context=multiprocessing.get_context("spawn")) as pool:
        jobs = [pool.submit(_video_worker, str(recording.folder), s, str(ws.video(s))) for s in recording.cameras]
        for n, job in enumerate(as_completed(jobs), start=1):
            job.result()
            progress("video", n / len(jobs))
    left_out = unreadable_cameras(recording, ws)
    if len(left_out) == len(recording.cameras):
        raise StepFailed("None of the color images of this recording could be read.")
    made = len(recording.cameras) - len(left_out)
    return "; ".join([f"{made} preview video{'' if made == 1 else 's'}", *(f"camera {serial} left out: {why}" for serial, why in left_out.items())])


def unreadable_cameras(recording: Recording, ws: Workspace) -> dict[str, str]:
    """The cameras for which the video step could read no color image, each with the reason it is left out.

    Every step after the video treats the recording as made without such a camera
    (``process_recording``). With no picture, no hand can be found in its view, so it
    could not be related to the other camera anyway, and every step can work from
    one camera.
    """
    left_out = {}
    for serial, camera in recording.cameras.items():
        if no_readable_image(read_json(ws.video(serial).with_suffix(".json"), {}) or {}):
            left_out[serial] = f"none of its {camera.n_color} color images could be read"
    return left_out


def frame_stride(settings: Settings, camera: Camera) -> int:
    """The stride, in color frames, at which hands are detected in one camera's video.

    This is Settings.frame_stride, lowered where it would sample the hand's position
    fewer than measures.MIN_RATE_HZ times a second, below which no movement measure
    can be computed. A camera that records 30 frames a second is therefore analyzed
    frame by frame. So is a camera whose frame rate is not known (fewer than two
    color frames).
    """
    fps = camera.fps
    return min(settings.frame_stride, max(1, int(fps // measures.MIN_RATE_HZ))) if np.isfinite(fps) else 1


def step_hands(recording: Recording, ws: Workspace, settings: Settings, progress: Progress) -> str:
    models = hand_models(settings)
    missing = missing_model_files(settings.models, models)
    if missing:
        raise StepFailed("Model files are missing from the models folder: " + ", ".join(missing)
                         + ". Fetch or copy them on the app's Set up page (Settings, then 'Open the set-up page'); "
                         "from a terminal, run 'python -m ue_assess download-models'.")
    # One process per camera: the detectors keep a core busy each, and the cameras
    # are independent.
    strides = {s: frame_stride(settings, camera) for s, camera in recording.cameras.items()}
    context = multiprocessing.get_context("spawn")
    with context.Manager() as manager, ProcessPoolExecutor(max_workers=len(recording.cameras), mp_context=context) as pool:
        queue = manager.Queue()
        jobs = [
            pool.submit(_hands_worker, str(recording.folder), s, str(settings.models), models, strides[s], str(ws.hands(s)), queue)
            for s in recording.cameras
        ]
        fractions = {s: 0.0 for s in recording.cameras}
        pending = set(jobs)
        while pending:
            pending = {j for j in pending if not j.done()}
            try:
                serial, fraction = queue.get(timeout=0.5)
                fractions[serial] = fraction
                progress("hands", sum(fractions.values()) / len(fractions))
            except queue_module.Empty:
                pass  # nothing new in the last half second
        for job in jobs:
            job.result()

    found = []
    for serial in recording.cameras:
        det = Detections2D.load(ws.hands(serial))
        with_hand = sum(1 for k in range(len(det.time)) if any((det.scores[m][k] > 0).any() for m in det.models))
        found.append(f"{serial}: hand seen in {100 * with_hand / max(1, len(det.time)):.0f}% of frames")
        if strides[serial] < settings.frame_stride:
            used = "every frame" if strides[serial] == 1 else f"one frame in {strides[serial]}"
            found[-1] += (f" ({used} analyzed rather than one in {settings.frame_stride}, as the camera records only "
                          f"{recording.cameras[serial].fps:.0f} frames a second)")
    return "; ".join(found)


def requested_reference(settings: Settings, cameras) -> str:
    """The reference camera for a recording with these cameras (serial numbers): the one set in Settings when it is
    among them, otherwise the one whose serial number sorts first."""
    return settings.reference_camera if settings.reference_camera in cameras else min(cameras)


def older_than_settings(ws: Workspace, settings: Settings) -> str | None:
    """The earliest step that ran with settings different from the current ones, or None.

    That step is the calibration, when Settings now selects a different reference
    camera than the calibration was asked to use (``requested_reference``, stored
    under "settings_read"). The calibration may have ended up with another reference
    than it was asked for (``geometry.calibrate.keep_one_camera``); that alone is no
    reason to run it again. A calibration that does not record what it was asked for
    is taken to have been asked for the reference it has.
    """
    written = read_json(ws.path("calibration.json")) or {}
    if not written.get("world_from_camera"):
        return None
    asked = (written.get("settings_read") or {}).get("reference", written.get("reference"))
    return "calibration" if requested_reference(settings, written["world_from_camera"]) != asked else None


def step_calibration(recording: Recording, ws: Workspace, settings: Settings, progress: Progress, entry: RecordingEntry) -> str:
    detections = {s: Detections2D.load(ws.hands(s)) for s in recording.cameras}
    requested = requested_reference(settings, recording.cameras)
    rig = calibrate_rig(recording.cameras, detections, clock_shared=recording.clock_shared, reference=requested,
                        marker_scale=settings.marker_check_line_mm / 100.0)
    neighbors = _same_day_calibrations(entry, settings) if rig.unlinked else []
    for serial in list(rig.unlinked):
        _borrow_relation(rig, serial, recording, detections, entry, neighbors)
    keep_one_camera(rig, detections)
    move_review_times(ws, _read_calibration(ws), rig, recording.clock_shared)
    write_json(ws.path("calibration.json"), {**rig.to_dict(), "settings_read": {"reference": requested}})
    if len(recording.cameras) == 1:
        return "one camera: positions come from its depth sensor only"
    told = [f"{serial}: {report['grade']}, from {report['method']}" for serial, report in rig.reports.items()]
    if len(rig.linked) == 1:
        told.append(f"only {rig.reference} is used")
    return "; ".join(told)


# The entries of a review that are times on the recording's timeline, besides the time of each mark ("t").
TIMED_ENTRIES = ("trial_start_s", "trial_end_s")


def review_times(review: dict) -> list[float]:
    """The times on the timeline that a review holds."""
    return [review[key] for key in TIMED_ENTRIES if review.get(key) is not None] + [mark["t"] for mark in review.get("marks") or []]


def _moved_review(review: dict, shift_s: float, camera: str) -> dict:
    """The review with every time on the timeline moved by ``shift_s``, so that it follows the clock of ``camera``.

    Times are held at zero, because the app refuses to store a negative time (on
    the demo recordings the offset between two cameras sharing a clock was at most
    7 ms). If that would put both ends of a marked span at zero, the span keeps its
    length instead: the app refuses to store a span without length, and that refusal
    would also block whatever else the clinician saves next.
    """
    moved = {**review, "timeline_camera": camera}
    for key in TIMED_ENTRIES:
        if review.get(key) is not None:
            moved[key] = max(0.0, review[key] + shift_s)
    if review.get("marks"):
        def moved_span(mark: dict) -> dict:
            start = max(0.0, mark["t"] + shift_s)
            if mark.get("t_end") is None:
                return {**mark, "t": start}
            # A span keeps its length: its end moves with its beginning.
            end = max(0.0, mark["t_end"] + shift_s)
            return {**mark, "t": start, "t_end": end if end > start else start + (mark["t_end"] - mark["t"])}

        moved["marks"] = [moved_span(mark) for mark in review["marks"]]
    return moved


def move_review_times(ws: Workspace, previous: RigCalibration | None, rig: RigCalibration, clock_shared: bool) -> None:
    """Keep the times the clinician entered on the timeline at the same moments when the reference camera changes.

    The timeline follows the reference camera's clock (geometry.calibrate). The
    review stores the trial's start and end and the marks as seconds on it. It also
    stores the camera whose clock they follow under "timeline_camera", which the app
    writes when it saves them. Without that entry they follow the reference of the
    previous calibration (``previous``, None when there is none).

    When this calibration has a different reference, the times are moved by the
    offset between the two cameras' clocks. If both this calibration and the previous
    one related the two cameras, the offset is the mean of their two measurements;
    otherwise it is the measurement of the one that did. Each calibration measures
    the offset from its own reference and the two need not agree (6.87 and 0 ms on
    the demo Functional Dexterity Test). With the mean, changing the reference and
    changing it back returns the times exactly to where they were; with either
    measurement alone, each round trip would shift them by the difference between
    the two.

    If neither calibration related the two cameras but both are on the computer's
    shared clock, they differ only by the time each takes to deliver a picture (at
    most 7 ms on the demo recordings, under half a frame), and the times are kept
    as they are. Otherwise the offset between the two clocks is unknown: the times
    keep following the camera they followed, and the task step asks the clinician
    to check them (``timeline_check``). Only the times are changed; nothing else
    the clinician entered is touched.
    """
    def move(review: dict) -> dict | None:
        follows = review.get("timeline_camera") or (previous.reference if previous is not None else None)
        if not review_times(review) or follows is None or follows == rig.reference:
            return None
        offsets = [measured.time_offset_s.get(follows, 0.0) - measured.time_offset_s.get(rig.reference, 0.0)
                   for measured in (rig, previous) if measured is not None and {follows, rig.reference} <= set(measured.linked)]
        if offsets:
            return _moved_review(review, float(np.mean(offsets)), rig.reference)
        if clock_shared:
            return _moved_review(review, 0.0, rig.reference)
        # Record which camera the times follow, so that the task step can ask about them.
        return None if review.get("timeline_camera") == follows else {**review, "timeline_camera": follows}

    ws.update_review(move)


def timeline_check(review: dict, rig: RigCalibration) -> str | None:
    """The check to raise when the entered trial times follow a different camera's clock than the timeline, with no
    known offset between the two (``move_review_times``); None otherwise."""
    follows = review.get("timeline_camera")
    if not follows or follows == rig.reference or all(review.get(key) is None for key in TIMED_ENTRIES):
        return None
    return (f"The start and end of the trial were entered on the clock of camera {follows}, which this analysis could not relate "
            f"to the clock it follows, that of camera {rig.reference}. Please check them on the timeline.")


# A camera counts as being in the same place as in another recording when its own
# measurement of the table (tilt and height above it) is the same in both. "The
# same" means within three times the agreement measured between recordings made
# minutes apart with untouched cameras (about 0.1 degrees and 1 mm; at most 0.10
# degrees and 0.8 mm across the three recordings of the demo visit). A camera slid
# along the table or turned about the vertical keeps its tilt and height, which is
# why a borrowed relation must also fit what this recording shows of the hand.
SAME_TILT_DEG = 0.3
SAME_HEIGHT_M = 0.003


def _read_calibration(ws: Workspace) -> RigCalibration | None:
    try:
        return RigCalibration.load(ws.path("calibration.json"))
    except (OSError, ValueError, KeyError):
        return None  # missing or damaged: it has nothing to lend


def _same_day_calibrations(entry: RecordingEntry, settings: Settings) -> list[tuple[RecordingEntry, Workspace, RigCalibration]]:
    """The patient's other recordings of the same day whose calibration is done with the current code."""
    day = entry.started_at.date() if entry.started_at else None
    patient = next((p for p in scan_data_folders(settings.data_roots()) if p.id == entry.patient), None) if day else None
    found = []
    for other in patient.recordings if patient else []:
        if other.id == entry.id or not other.started_at or other.started_at.date() != day:
            continue
        ws = Workspace.for_recording(settings.library, other.patient, other.id)
        if ws.step_state("calibration") == "done" and (rig := _read_calibration(ws)) is not None:
            found.append((other, ws, rig))
    return found


def _asked_reference(ws: Workspace, rig: RigCalibration) -> str:
    """The reference camera a recording's calibration was asked to use (its "settings_read"). That is the reference
    it has, unless no camera could be related to it (geometry.calibrate.keep_one_camera)."""
    return ((read_json(ws.path("calibration.json")) or {}).get("settings_read") or {}).get("reference", rig.reference)


def _lends(lender: RigCalibration, reference: str, borrower: RigCalibration, serial: str) -> bool:
    """Whether ``lender`` itself measured the relation of camera ``serial`` to camera ``reference`` well enough, with
    both cameras placed as they were for ``borrower``. ``reference`` is the camera the borrower's calibration was
    asked to use as the reference."""
    report = lender.reports.get(serial, {})
    if (lender.reference != reference or serial in lender.unlinked or "borrowed_from" in report
            or report.get("grade") not in ("good", "fair")):
        return False
    return all(
        np.degrees(np.arccos(np.clip(borrower.table_plane[s].normal @ lender.table_plane[s].normal, -1.0, 1.0))) < SAME_TILT_DEG
        and abs(borrower.table_plane[s].d - lender.table_plane[s].d) < SAME_HEIGHT_M
        for s in (reference, serial)
    )


def _relation_key(rig: RigCalibration, serial: str) -> str:
    """Fingerprint of camera ``serial``'s pose relative to the reference camera, and of its clock offset.

    Rounded to a micrometer, a microradian and a microsecond, far finer than the
    calibration resolves, so that the same measurement always gives the same key.
    """
    relation = rig.world_from_camera[serial].inverse().compose(rig.world_from_camera[rig.reference])
    numbers = np.concatenate([relation.R.ravel(), relation.t, [rig.time_offset_s.get(serial, 0.0)]])
    # Adding zero turns a rounded -0.0 into 0.0, which has different bytes.
    return hashlib.sha256((np.round(numbers, 6) + 0.0).tobytes()).hexdigest()[:16]


def _borrow_relation(rig: RigCalibration, serial: str, recording: Recording, detections: dict[str, Detections2D],
                     entry: RecordingEntry, neighbors: list[tuple[RecordingEntry, Workspace, RigCalibration]]) -> None:
    """Relate a camera through another recording of the same visit, if that is safe.

    When the two cameras hardly ever see the hand together (a test done close to one
    of them, a camera partly blocked), their relation cannot be measured from this
    recording. Cameras are rarely moved during a visit, so the relation measured in
    the nearest recording of the same day is used instead, on three conditions:
    both cameras measure the table at the same tilt and height as they did there;
    the borrowed relation fits whatever this recording does show of the hand in both
    views; and the result is never graded better than "fair", with its origin stated.
    A recording whose relation does not fit is passed over for the next nearest.

    The relations that could be lent are listed in the report as
    ``lenders_considered`` (recording id: relation fingerprint), so that
    ``reopen_borrowers`` can tell when a recording calibrated afterward offers one
    this recording has not seen.
    """
    candidates = sorted(((abs((other.started_at - entry.started_at).total_seconds()), other, theirs)
                         for other, _, theirs in neighbors if _lends(theirs, rig.reference, rig, serial)), key=lambda c: c[0])
    considered = {other.id: _relation_key(theirs, serial) for _, other, theirs in candidates}
    rig.reports[serial]["lenders_considered"] = considered
    for _, other, theirs in candidates:
        other_from_reference = theirs.world_from_camera[serial].inverse().compose(theirs.world_from_camera[rig.reference])
        offset = -theirs.time_offset_s.get(serial, 0.0)
        fit = check_relation(recording.cameras[rig.reference], recording.cameras[serial], detections[rig.reference], detections[serial],
                             rig.table_plane[rig.reference], rig.table_plane[serial], other_from_reference, offset)
        if fit is not None and fit[0] > FAIR["reprojection_px"]:
            continue  # what this recording shows of the hand contradicts it
        rig.world_from_camera[serial] = rig.world_from_camera[rig.reference].compose(other_from_reference.inverse())
        rig.time_offset_s[serial] = -offset
        rig.unlinked.remove(serial)
        minutes = abs((other.started_at - entry.started_at).total_seconds()) / 60.0
        rig.reports[serial] = {
            "grade": "fair",
            "method": "another recording of the same visit",
            "borrowed_from": other.name,
            "frames": fit[1] if fit else 0,
            "reprojection_px": fit[0] if fit else None,
            "note": (f"The two cameras were related using the recording made {minutes:.0f} min "
                     f"{'earlier' if other.started_at < entry.started_at else 'later'} ({other.name}), "
                     "because they saw too little of the hand together in this one. Both cameras stood at the same height and tilt in the two recordings"
                     + (f", and the borrowed relation fits this recording's hand to {fit[0]:.1f} px." if fit else
                        "; this recording itself offers nothing to check the relation against.")),
            "lenders_considered": considered,
        }
        return


def reopen_borrowers(entry: RecordingEntry, settings: Settings) -> list[RecordingEntry]:
    """Send the same day's recordings back to calibration when this one lends something they have not considered.

    Called once this recording's calibration is done. Another recording of the day
    is reopened when, for a camera it could not relate itself, what this recording
    lends differs from what the other considered when it was calibrated: this
    recording was not calibrated then, or now measures a different relation, or
    lends none anymore. The calibrations of a visit's recordings therefore come out
    the same in whatever order they are processed. A recording lends only its own
    measurement, which calibrating it again does not change, so the reopening
    terminates. Reopening forgets the calibration and every later step; they run
    again the next time the recording is processed.

    The relation compared is the one to the reference camera the other recording's
    calibration was asked to use. If that recording could relate no camera to it and
    kept another camera alone (geometry.calibrate.keep_one_camera), the report for
    the camera it tried to relate is filed under the asked-for reference, and the
    camera it tried to relate is the one it kept.
    """
    lender = _read_calibration(Workspace.for_recording(settings.library, entry.patient, entry.id))
    # A one-camera recording has no relation to lend. Returning here also skips the
    # scan of the data folders after each one-camera recording.
    if lender is None or len(lender.world_from_camera) < 2:
        return []
    reopened = []
    for other, ws, theirs in _same_day_calibrations(entry, settings):
        asked = _asked_reference(ws, theirs)
        for serial, report in theirs.reports.items():
            if serial not in theirs.unlinked and "borrowed_from" not in report:
                continue  # related by its own measurement
            sought = theirs.reference if serial == asked else serial
            offered = _relation_key(lender, sought) if _lends(lender, asked, theirs, sought) else None
            if report.get("lenders_considered", {}).get(entry.id) != offered:
                ws.invalidate_from("calibration")
                reopened.append(other)
                break
    return reopened


def step_skeleton(recording: Recording, ws: Workspace, settings: Settings, progress: Progress) -> str:
    detections = {s: Detections2D.load(ws.hands(s)) for s in recording.cameras}
    rig = RigCalibration.load(ws.path("calibration.json"))
    skeleton = build_skeleton(recording.cameras, detections, rig)
    skeleton.save(ws.path("skeleton.npz"))
    if not skeleton.hands:
        return "no hand was found in this recording"
    parts = []
    for hand in skeleton.hands:
        seconds = hand.present.sum() * (float(skeleton.time[1] - skeleton.time[0]) if len(skeleton.time) > 1 else 0.0)
        both = (hand.state == TWO_VIEWS).any(axis=1).sum() / max(1, hand.present.sum())
        parts.append(f"{hand.side} hand for {seconds:.0f} s ({100 * both:.0f}% seen by two cameras)")
    return "; ".join(parts)


# The review entries each step reads: the task step reads all five; the measures
# step (measures.compute and results.assemble) reads the test, the hand and the
# trial times. Each step stores the values it read in its file under "review_read".
REVIEW_READ = {"task": ("task", "hand", "trial_start_s", "trial_end_s", "penalties"),
               "measures": ("task", "hand", "trial_start_s", "trial_end_s")}
# What each of those entries is called in a sentence.
REVIEW_ENTRIES = {"task": "the test", "hand": "the hand", "trial_start_s": "the start of the trial", "trial_end_s": "the end of the trial",
                  "penalties": "the penalties"}


def review_read(review: dict, step: str) -> dict:
    """The entries of ``review`` that ``step`` reads."""
    return {key: review.get(key) for key in REVIEW_READ[step]}


def why_again(ws: Workspace, step: str) -> str:
    """Why ``step`` runs again, given that it read a different review than the one stored now (``older_than_review``).

    Either an earlier version of the software ran it last (it is out of date, or its
    file does not record what it read), or the review entries it read have changed
    since, in which case they are named. The result is a clause that follows "Run again".
    """
    read = (read_json(ws.path(f"{step}.json")) or {}).get("review_read")
    now = review_read(ws.review(), step)
    changed = [REVIEW_ENTRIES[key] for key in REVIEW_READ[step] if read and read.get(key) != now[key]]
    if not changed or ws.step_state(step) == "outdated":
        return "because it was last run by an earlier version of the software"
    listed = changed[0] if len(changed) == 1 else ", ".join(changed[:-1]) + " and " + changed[-1]
    return f"because {listed} entered for this recording changed after it last ran"


def older_than_review(ws: Workspace) -> str | None:
    """The earliest step that read review values different from the current ones, or None.

    A result built from those values is older than the review: it is not compared or
    reported, and it is analyzed again from that step. A file that does not record
    what it read is treated as having read different values.
    """
    review = ws.review()
    for step in REVIEW_READ:
        written = read_json(ws.path(f"{step}.json"))
        if written is not None and written.get("review_read") != review_read(review, step):
            return step
    return None


def no_apparatus(named: str | None) -> tuple[str, str]:
    """What to tell the clinician when no apparatus was found, as a note and a check; ``named`` is the test they chose, if any."""
    if named is None:
        return "No test apparatus was recognized on the table.", results.WHICH_TEST
    return (f"The apparatus of the {tasks.NAMES[named]} could not be found on the table, so the test could not be read.",
            "Please check that both cameras see the whole apparatus.")


# How the task step treats an image whose file could not be decoded, by kind of
# image (TableScene.color_frame and TableScene.depth_frame).
UNREADABLE_IMAGE = {"color": "left out", "depth": "treated as showing nothing"}
# The words a sentence uses for images taken during the timed part.
DURING = " during the timed part"

# A gap of lost frames matters to the score only when the frames on either side of
# it are further apart than this. A moment that fell in a shorter gap is still placed
# to within a tenth of a second, finer than any of the three scores is meaningfully
# reported. At 30 frames a second a gap exceeds this from 3 lost frames on (4 frame
# intervals between the frames on either side), at 60 from 6 on.
LONG_GAP_S = 0.1


def _unreadable(count: int, kind: str, camera: str, when: str) -> str:
    """The sentence on ``count`` images of one kind ("color" or "depth") of ``camera`` that reading the test needed
    and could not read; ``when`` says when they were taken."""
    return (f"Of the {kind} images needed to read the test, {count} taken by {camera}{when} could not be read and "
            f"{'was' if count == 1 else 'were'} {UNREADABLE_IMAGE[kind]}.")


def _lost(gaps: list[Gap], camera: str, when: str) -> str:
    """The one sentence on the color and depth frames of ``camera`` lost in ``gaps``; ``when`` says when."""
    lost = {kind: sum(gap.lost for gap in gaps if gap.kind == kind) for kind in ("color", "depth")}
    frames = " and ".join(f"{n} {kind} {'frame' if n == 1 else 'frames'}" for kind, n in lost.items() if n)
    if all(gap.counted for gap in gaps):
        return f"{camera[:1].upper()}{camera[1:]} dropped {frames}{when}."
    return f"{camera[:1].upper()}{camera[1:]} lost about {frames}{when}; times next to where they were lost are less exact."


def _long_gap(gap: Gap, camera: Camera) -> bool:
    """Whether the frames on either side of a gap in one of ``camera``'s streams are further apart than LONG_GAP_S.

    They are ``gap.lost`` + 1 frame intervals apart, or more when their time stamps
    say so: frames that arrived late after a gap
    make it longer than the lost frames alone. The time difference is counted in
    whole intervals, so that time-stamp jitter cannot tip the result. The interval
    comes from the frame rate the camera was set to, a whole number of frames a second,
    which the median spacing of the stream's frames gives to within a fraction of a frame.
    """
    rate = round(1.0 / float(np.median(np.diff(camera.color_time if gap.kind == "color" else camera.depth_time))))
    return max(gap.lost + 1, round((gap.end - gap.start) * rate)) / rate > LONG_GAP_S


def _in_timed_part(start: np.ndarray, end: np.ndarray, trial: Trial | None) -> tuple[np.ndarray, str]:
    """The problems, each spanning ``start`` to ``end`` on the shared timeline, that overlap the timed part, with the
    words that say so (``DURING``). While the timed part is not known, all of them, with no words."""
    if trial is None or trial.start is None or trial.end is None:
        return np.ones(len(start), dtype=bool), ""
    return (end >= trial.start) & (start <= trial.end), DURING


def image_problems(scene: TableScene, rig: RigCalibration, trial: Trial | None) -> tuple[list[str], list[str]]:
    """The notes and remarks about images the task step needed and did not have.

    There are two kinds. Images whose file could not be decoded are treated by the
    task step as a frame the camera did not take (color) or one in which the sensor
    measured nothing (depth; TableScene.color_frame and depth_frame). The others are
    frames the camera lost (``Camera.gaps``). Images outside the timed part change
    nothing and are not reported. Those inside it, or anywhere while it is not known,
    can change the score and are notes (results.quality_panel lowers the recording's
    overall status for them), except frames lost in gaps no longer than LONG_GAP_S,
    which are remarks. A camera is named by its serial number, as in the quality
    panel; the app substitutes the name from Settings when it shows the sentence
    (results.name_cameras).
    """
    notes, remarks = [], []
    for serial, camera in scene.cameras.items():
        named = f"camera {serial}"
        offset = rig.time_offset_s.get(serial, 0.0)
        for kind, frames, taken in (("depth", scene.unreadable_depth[serial], camera.depth_time),
                                    ("color", scene.unreadable_color[serial], camera.color_time)):
            times = taken[sorted(frames)] + offset
            chosen, when = _in_timed_part(times, times, trial)
            if chosen.any():
                notes.append(_unreadable(int(chosen.sum()), kind, named, when))
        lost = [gap for gap in camera.gaps if gap.lost]
        if not lost:
            continue
        chosen, when = _in_timed_part(np.array([gap.start for gap in lost]) + offset, np.array([gap.end for gap in lost]) + offset, trial)
        told = [gap for gap, c in zip(lost, chosen) if c]
        long = [gap for gap in told if _long_gap(gap, camera)]
        short = [gap for gap in told if gap not in long]
        if long:
            notes.append(_lost(long, named, when))
        if short:
            remarks.append(_lost(short, named, f"{when}, in {'a gap' if len(short) == 1 else 'gaps'} of a tenth of a second or less"))
    return notes, remarks


def step_task(recording: Recording, ws: Workspace, settings: Settings, progress: Progress, entry: RecordingEntry) -> str:
    rig = RigCalibration.load(ws.path("calibration.json"))
    skeleton = Skeleton3D.load(ws.path("skeleton.npz"))
    # Times saved after this calibration ran, while the screen still showed an earlier
    # result, follow that result's reference camera (server.app.save_review). The
    # calibration could not move them, so they are moved now.
    move_review_times(ws, None, rig, recording.clock_shared)
    review = ws.review()
    scene = TableScene(recording, rig)
    task, apparatus, report = tasks.identify(scene, skeleton, entry.task_hint, review.get("task"))
    result = tasks.analyze(task, scene, skeleton, apparatus, review, settings.test_rules) if apparatus is not None else None
    notes, remarks = image_problems(scene, rig, result.trial if result is not None else None)
    clock = timeline_check(review, rig)
    checks = [clock] if clock else []
    read = review_read(review, "task")
    if result is None:
        note, check = no_apparatus(task)
        write_json(ws.path("task.json"), {"task": None, "selection": report, "notes": [note, *notes], "checks": [check, *checks],
                                          "review_read": read})
        return "no test apparatus recognized"
    data = result.to_dict()
    data["notes"] = [*data["notes"], *notes]
    data["remarks"] = [*data["remarks"], *remarks]
    data["checks"] = [*data["checks"], *checks]
    data["review_read"] = read
    # The penalty counts appear only once penalties are entered, but the app needs
    # their names before that, to label the boxes they are entered in.
    named = [*data["counts"], *(f"penalty_{kind}" for kind in tasks.penalty_kinds(task))]
    data["count_labels"] = {key: tasks.count_label(key) for key in named}
    data["selection"] = report
    write_json(ws.path("task.json"), data)
    value = result.outcome.value
    shown = "not available" if value is None else f"{value:g} {result.outcome.unit}"
    return f"{task}: {result.outcome_label.lower()} {shown} ({result.outcome.status}); test {result.trial.status}"


def step_measures(recording: Recording, ws: Workspace, settings: Settings, progress: Progress, entry: RecordingEntry) -> str:
    skeleton = Skeleton3D.load(ws.path("skeleton.npz"))
    review = ws.review()
    computed = measures.compute(skeleton, read_json(ws.path("task.json")), review)
    write_json(ws.path("measures.json"), {**computed, "review_read": review_read(review, "measures")})
    result = results.assemble(entry, recording, ws)
    # Counted from the result, which lists each joint's lowest, highest and range among the measures as well.
    joints = len((result.get("rom") or {}).get("joints") or [])
    own = sum(measure.get("group") != "Range of motion" for measure in result["measures"])
    return f"{own} measures" + (f", {joints} joint angles" if joints else "")


STEP_FUNCTIONS = {
    "video": step_video,
    "hands": step_hands,
    "calibration": step_calibration,
    "skeleton": step_skeleton,
    "task": step_task,
    "measures": step_measures,
}
# Steps that need the recording's entry from the data folders (patient, day, folder hint).
NEEDS_ENTRY = {"calibration", "task", "measures"}


def process_recording(entry: RecordingEntry, settings: Settings, *, force_from: str | None = None,
                      progress: Progress | None = None, only: tuple[str, ...] | None = None,
                      on_reopen: Callable[[RecordingEntry], None] | None = None,
                      notice: Callable[[str], None] | None = None) -> Workspace:
    """Bring one recording's analysis up to date.

    ``force_from`` re-runs that step and everything after it even if it is done.
    ``only`` restricts the run to the named steps (used by tests and the command
    line). Whatever these two say, a result older than the settings
    (``older_than_settings``) or than the review (``older_than_review``) is analyzed
    again from the earliest step affected. Unless an earlier step runs first,
    ``notice`` receives the reason (``why_again``) before the run starts, and the
    step's message starts with the same reason. Every step after the video leaves
    out the cameras with no readable color image
    (``unreadable_cameras``). Raises StepFailed for the first step that fails; a
    recording that cannot be read fails the first step that needed it. A finished
    calibration can send other recordings of the same visit back to calibration
    (``reopen_borrowers``); each is passed to ``on_reopen``, so that a batch can
    analyze it again before it ends.
    """
    progress = progress or (lambda step, fraction: None)
    ws = Workspace.for_recording(settings.library, entry.patient, entry.id)
    # A step that read review values different from the current ones runs again with
    # every step after it, unless an earlier step runs first. Recomputing the measures
    # alone would mark the result with the current review although the test was read
    # with an older one. The reason is worked out before any step is forgotten,
    # because a forgotten step looks as if it had never run.
    stale = older_than_review(ws)
    why = why_again(ws, stale) if stale else None
    # The calibration comes before every step that reads the review.
    if older_than_settings(ws, settings):
        stale, why = "calibration", "because the reference camera chosen in Settings changed after it last ran"
    if force_from:
        ws.invalidate_from(force_from)
    wanted = [step for step in STEPS if not only or step in only]
    first = next((step for step in wanted if ws.step_state(step) != "done"), None)
    if stale and first is not None and STEPS.index(first) < STEPS.index(stale):
        stale = None
    if stale:
        ws.invalidate_from(stale)
        wanted = [step for step in STEPS if step in wanted or STEPS.index(step) >= STEPS.index(stale)]
        first = stale
    if first is None:
        return ws
    # The notice is also given when the step was going to run anyway, because it was
    # asked for or left waiting by a correction saved in the app.
    if stale and notice:
        notice(f"{stale} runs again {why}.")
    # The first step is announced before the recording is opened, which takes a
    # moment on an external drive.
    progress(first, 0.0)
    try:
        recording = open_recording(entry.folder)
    except RecordingError as exc:
        ws.mark(first, "failed", f"The recording could not be read: {exc}")
        raise StepFailed(f"{first}: the recording could not be read: {exc}") from exc
    except Exception as exc:
        log.exception("%s: opening the recording %s failed", first, entry.id)
        ws.mark(first, "failed", f"The recording could not be read. {plain_failure(exc)}", technical=technical(exc), detail=traceback.format_exc())
        raise StepFailed(f"{first}: the recording could not be read. {plain_failure(exc)}") from exc

    for step in wanted:
        if ws.step_state(step) == "done":
            continue
        # Once a step is redone, everything built on it is out of date, whether or
        # not this run goes on to redo it.
        ws.invalidate_from(step)
        ws.mark(step, "running", progress=0.0)
        if step != first:
            progress(step, 0.0)
        try:
            report = lambda s, f, _step=step: (ws.mark(_step, "running", progress=f), progress(s, f))  # noqa: E731
            extra = (entry,) if step in NEEDS_ENTRY else ()
            given = recording if step == "video" else recording.leaving_out(unreadable_cameras(recording, ws))
            message = STEP_FUNCTIONS[step](given, ws, settings, report, *extra)
            if step == stale:
                message = f"Run again {why}. {message}"
        except StepFailed as exc:
            ws.mark(step, "failed", str(exc))
            raise
        except Exception as exc:
            # The sentence is what the app shows; the error's own name and text go with it for the hover help, and the
            # whole trace into the log and the status file.
            log.exception("%s failed for the recording %s", step, entry.id)
            ws.mark(step, "failed", plain_failure(exc), technical=technical(exc), detail=traceback.format_exc())
            raise StepFailed(f"{step}: {plain_failure(exc)}") from exc
        ws.mark(step, "done", message)
        if step == "calibration":
            for other in reopen_borrowers(entry, settings):
                if on_reopen:
                    on_reopen(other)
    return ws
