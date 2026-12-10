"""Assemble what the web app shows for one recording.

The analysis steps each leave their own file in the recording's workspace. This
module gathers them into ``result.json`` plus a few plain binary files for the
per-frame data (hand positions for the 3D view and for the overlay on each video).
The app reads only these; it never recomputes anything.

Binary files are little-endian arrays without a header; ``result.json`` states each
one's shape:

    skeleton.f32             float32 [samples, hands, 21, 3]  world meters, NaN = missing
    skeleton_quality.u8      uint8   [samples, hands, 21, 2]  (state, error in mm capped at 255)
    overlay_<serial>.f32     float32 [video frames, hands, 21, 2]  pixel position in that camera
    curves.f32               float32 [samples, series]  the curves of the timeline, NaN = no value

The curves have their own timeline (``result["curves"]``: "t0", "dt"), and "series"
there describes each column (``ue_assess.curves``).
"""

from __future__ import annotations

import re
import zlib
from collections import Counter

import numpy as np

from ue_assess import rom
from ue_assess.compare import as_fact, one_camera, restates_one_camera
from ue_assess.geometry.calibrate import RigCalibration
from ue_assess.io.data_folders import RecordingEntry
from ue_assess.io.recording import Camera, Recording
from ue_assess.io.video import unreadable_frames_issue
from ue_assess.model import ESTIMATED, ESTIMATED_SHARE, MEASURED, MEASURED_SHARE, UNAVAILABLE, UNRELIABLE, worst
from ue_assess.numeric import missing_is_fine
from ue_assess.pose.fuse import INTERPOLATED, MISSING, TWO_VIEWS, Skeleton3D
from ue_assess.pose.hand_models import PALM
from ue_assess.tasks import ASK_WHO, BY_ANOTHER_PERSON
from ue_assess.tasks.bbt import OTHER_HAND
from ue_assess.workspace import STEPS, Workspace, read_json, replace_file, write_json

SCHEMA = 1

# A joint whose estimated error is above this is drawn as uncertain in the app, and
# a stretch of the recording where the palm is above it counts as poorly tracked.
# 15 mm is about the width of a fingertip: beyond that, a fingertip position cannot
# show which hole or block it is over.
UNCERTAIN_MM = 15.0

# Quality-panel items that ask for something, by key, and the review entry that answers
# each. Choosing the hand answers "Left or right". Choosing the test answers the
# disagreement between folder name and video, and also the request to check which test
# the recording shows when no apparatus was found (WHICH_TEST).
ANSWERED_BY = {"side": "hand", "task": "task"}
# The check raised when no apparatus was found and no test was chosen (pipeline.no_apparatus).
WHICH_TEST = "Please check in the video which test the recording shows, if any."


def _write_array(ws: Workspace, name: str, array: np.ndarray) -> dict:
    path = ws.path(name)
    tmp = path.with_name(name + ".tmp")
    array.tofile(tmp)
    # Replace atomically: the server may be sending the old file to the app right now.
    replace_file(tmp, path)
    return {"file": name, "shape": list(array.shape), "dtype": str(array.dtype)}


def tracking_runs(time: np.ndarray, state: np.ndarray, error_mm: np.ndarray) -> list[list]:
    """Summarize how the palm was tracked over time as ``[from, to, label]`` runs.

    Labels: "two cameras", "one camera", "interpolated", "uncertain" (tracked, but the
    estimated error is large) and "not tracked".
    """
    palm_state = state[:, list(PALM)]
    palm_error = error_mm[:, list(PALM)]
    labels = np.full(len(time), "not tracked", dtype=object)
    known = (palm_state != MISSING).sum(axis=1) >= 3
    with missing_is_fine():  # instants with no palm joint at all
        typical_error = np.nanmedian(np.where(palm_state != MISSING, palm_error, np.nan), axis=1)
    two = (palm_state == TWO_VIEWS).sum(axis=1) >= 3
    interpolated = (palm_state == INTERPOLATED).sum(axis=1) >= 3
    labels[known] = "one camera"
    labels[known & two] = "two cameras"
    labels[known & interpolated] = "interpolated"
    labels[known & (typical_error > UNCERTAIN_MM)] = "uncertain"

    runs: list[list] = []
    start = 0
    step = float(np.median(np.diff(time))) if len(time) > 1 else 0.0
    for k in range(1, len(time) + 1):
        if k == len(time) or labels[k] != labels[start]:
            runs.append([round(float(time[start]), 3), round(float(time[k - 1] + step), 3), str(labels[start])])
            start = k
    return runs


def _interpolate_skeleton(time: np.ndarray, xyz: np.ndarray, at: np.ndarray) -> np.ndarray:
    """Hand positions (T, 21, 3) at arbitrary times; NaN where either neighbor is missing, and at times more than
    one step before the first sample or after the last."""
    # One sample has no step; any spacing then gives the sample itself.
    step = time[1] - time[0] if len(time) > 1 else 1.0
    position = np.clip((at - time[0]) / step, 0, len(time) - 1)
    lower = np.floor(position).astype(int)
    upper = np.minimum(lower + 1, len(time) - 1)
    frac = (position - lower)[:, None, None]
    out = xyz[lower] * (1 - frac) + xyz[upper] * frac
    out[(at < time[0] - step) | (at > time[-1] + step)] = np.nan
    return out


def tested_hand_index(hands: list, task: dict, review: dict) -> int | None:
    """Which of the tracked hands did the test.

    In order of preference: the hand the detector saw working at the apparatus (it
    has already taken the clinician's entry into account); a hand on the side the
    clinician named; the hand that was in view longest, which the skeleton lists
    first.
    """
    working = task.get("working_hand_index")
    if working is not None and 0 <= working < len(hands):
        return working
    named = next((i for i, hand in enumerate(hands) if hand.side == review.get("hand")), None)
    if named is not None:
        return named
    return 0 if hands else None


def tested_forearm(recording: Recording, ws: Workspace, rig: RigCalibration, skeleton: Skeleton3D, hand: int | None,
                   instants: np.ndarray) -> rom.Forearm | None:
    """The forearm of the tested hand, fitted to the depth images at the given ``instants`` of the skeleton's timeline.

    None without a tested hand. ``hand`` is the tested hand's index among the skeleton's hands.

    The fit reads one depth image per camera and instant, which is by far the slowest
    part of assembling a result, and the measures are recomputed whenever the
    clinician moves the start or the end of the test. The fit is therefore cached in
    the workspace (forearm.npz) and reused as long as the fitting code, the hand's
    joint positions, the instants, and the cameras' positions and clock offsets are
    all unchanged.
    """
    if hand is None:
        return None
    xyz = skeleton.hands[hand].xyz
    placed = repr(sorted((serial, pose.to_dict()) for serial, pose in rig.world_from_camera.items())) + repr(sorted(rig.time_offset_s.items()))
    made_from = {"fit": rom.FIT_VERSION, "hand": zlib.crc32(xyz.astype(np.float32).tobytes()), "cameras": zlib.crc32(placed.encode()),
                 "instants": zlib.crc32(instants.astype(np.int64).tobytes())}
    forearm = rom.Forearm.load(ws.path("forearm.npz"), **made_from)
    if forearm is None:
        forearm = rom.follow_forearm(recording.cameras, rig, skeleton.time, xyz, instants)
        forearm.save(ws.path("forearm.npz"), **made_from)
    return forearm


def assemble(entry: RecordingEntry, recording: Recording, ws: Workspace) -> dict:
    """Write result.json and the binary series; return the result as a dict."""
    # The curves build on the measures, which take the tested hand from this module.
    from ue_assess import curves

    rig = RigCalibration.load(ws.path("calibration.json"))
    skeleton = Skeleton3D.load(ws.path("skeleton.npz"))
    task = read_json(ws.path("task.json"))
    measures = read_json(ws.path("measures.json"), {}) or {}
    review = ws.review()
    trial = (task or {}).get("trial") or {}
    timed = (trial["start"], trial["end"]) if trial.get("start") is not None and trial.get("end") is not None else None

    cameras = []
    for serial, camera in recording.cameras.items():
        table = read_json(ws.video(serial).with_suffix(".json"), {}) or {}
        # Each picture's time on the timeline all cameras share: the camera's own
        # time stamp plus the offset of its clock found by the calibration.
        offset = rig.time_offset_s.get(serial, 0.0)
        used = serial in skeleton.cameras_used
        cameras.append({
            "serial": serial,
            "fps": round(camera.fps, 2),
            "frames": camera.n_color,
            "width": camera.calibration.color.width,
            "height": camera.calibration.color.height,
            "video": ws.video(serial).name if ws.video(serial).is_file() else None,
            "video_fps": table.get("fps"),
            "video_times": [round(t + offset, 4) for t in table.get("times", [])],
            "used_for_3d": used,
            # A camera not related to the others has no known place in the world frame.
            "position": [round(float(v), 4) for v in rig.world_from_camera[serial].t] if used else None,
            "issues": camera.issues + _image_issues(camera, table, offset, timed, len(rig.unreadable_depth.get(serial, [])),
                                                    skeleton.unreadable_depth.get(serial, 0)),
        })

    hands = skeleton.hands
    n_hands = len(hands)
    T = len(skeleton.time)
    step = float(skeleton.time[1] - skeleton.time[0]) if T > 1 else 0.0
    series: dict = {}
    if n_hands:
        xyz = np.stack([h.xyz for h in hands], axis=1).astype(np.float32)  # (T, H, 21, 3)
        state = np.stack([h.state for h in hands], axis=1)
        error = np.stack([np.clip(np.nan_to_num(h.error_mm, nan=255.0), 0, 255) for h in hands], axis=1)
        series["skeleton"] = {**_write_array(ws, "skeleton.f32", xyz), "t0": float(skeleton.time[0]), "dt": step}
        series["skeleton_quality"] = _write_array(ws, "skeleton_quality.u8", np.stack([state, error.astype(np.uint8)], axis=-1).astype(np.uint8))
        series["overlay"] = {}
        for serial, camera in recording.cameras.items():
            if serial not in skeleton.cameras_used:
                # A camera that could not be related to the others has no known place
                # in the world frame, so nothing can be projected into its picture.
                continue
            at = camera.color_time + rig.time_offset_s.get(serial, 0.0)
            camera_from_world = rig.world_from_camera[serial].inverse()
            pixels = np.stack([
                camera.calibration.color.project(camera_from_world.apply(_interpolate_skeleton(skeleton.time, h.xyz, at)))
                for h in hands
            ], axis=1).astype(np.float32)
            series["overlay"][serial] = _write_array(ws, f"overlay_{serial}.f32", pixels)

    # The apparatus as each camera sees it, so the app can draw it on the videos
    # without knowing anything about camera geometry.
    display = ((task or {}).get("apparatus") or {}).get("display")
    if display:
        display["pixels"] = {}
        for serial, camera in recording.cameras.items():
            if serial not in skeleton.cameras_used:
                continue
            camera_from_world = rig.world_from_camera[serial].inverse()
            display["pixels"][serial] = {
                name: [[None if not np.isfinite(v) else round(float(v), 1) for v in uv]
                       for uv in camera.calibration.color.project(camera_from_world.apply(np.asarray(points, dtype=float)))]
                for name, points in display.items()
                if name != "pixels" and isinstance(points, list) and points and np.asarray(points).ndim == 2 and np.asarray(points).shape[1] == 3
            }

    tested = tested_hand_index(hands, task or {}, review)
    instants = curves.forearm_instants(skeleton.time, hands[tested]) if tested is not None else np.empty(0, dtype=int)
    timeline = curves.timeline(skeleton, task, review, tested_forearm(recording, ws, rig, skeleton, tested, instants))
    if timeline.described:
        _write_array(ws, timeline.described["file"], timeline.values)
    # A side entered by the clinician wins even if the software took that hand for
    # the other one: in that case the software's left/right call was the wrong one.
    tested_side = review.get("hand") or (hands[tested].side if tested is not None else None)

    hand_list = []
    for i, hand in enumerate(hands):
        hand_list.append({
            "index": i,
            "side": hand.side,
            "side_evidence": hand.side_evidence,
            "seconds_in_view": round(float(hand.present.sum() * step), 1),
            "tested": i == tested,
            "tracking": tracking_runs(skeleton.time, hand.state, hand.error_mm),
        })

    status = ws.status()
    result = {
        "schema": SCHEMA,
        # The code version each step ran with (workspace.STEP_VERSION when it ran).
        "versions": {step: (status.get(step) or {}).get("version") for step in STEPS},
        "recording": {
            "id": entry.id,
            "patient": entry.patient,
            "name": entry.name,
            "started_at": entry.started_at.isoformat() if entry.started_at else None,
            "duration_s": round(recording.duration, 2),
            "path_hint": entry.path_hint,
            "task_hint": entry.task_hint,
            "issues": recording.issues,
            # Cameras recorded but left out of the analysis (pipeline.unreadable_cameras).
            "left_out": [{"serial": serial, "why": why} for serial, why in recording.left_out.items()],
        },
        "cameras": cameras,
        "calibration": {"grade": rig.grade, "reference": rig.reference, "reports": rig.reports, "unlinked": rig.unlinked,
                        # Per camera: whether the flat surface taken for the table is one the hand works on.
                        "table_confirmed": {serial: report.get("confirmed_by_hand") for serial, report in rig.plane_reports.items()}},
        "hands": hand_list,
        "tested_hand": {
            "index": tested,
            "side": tested_side,
            "source": "clinician" if review.get("hand") else "detected",
            # What the software itself took the hand for, when the clinician said otherwise.
            "detected_side": hands[tested].side if tested is not None else None,
        },
        "task": task,
        # Each joint's lowest and highest angle and its range are listed with the measures, so comparisons include them.
        "measures": [*measures.get("measures", []), *(measure.to_dict() for measure in timeline.measures)],
        # Where the series are and what each is, the movements the measures used ("units"), and the speed of the
        # followed point as a list ("speed"), which is kept for one more version of the app.
        "curves": {**timeline.described, **measures.get("curves", {})},
        "cycles": measures.get("cycles", []),
        "phases": measures.get("phases", []),
        "rom": timeline.rom,
        "series": series,
        "review": review,
        "uncertain_mm": UNCERTAIN_MM,
    }
    result["quality"] = quality_panel(result)
    write_json(ws.path("result.json"), result)
    return result


def _image_issues(camera: Camera, table: dict, offset: float, timed: tuple[float, float] | None, calibration: int, hands: int) -> list[str]:
    """Remarks on a camera's images that exist but could not be decoded, and on gaps in its video that lost no frame.

    ``table`` is the timing table of the camera's preview video. Building it reads
    every color image, and ``stand_ins`` lists the images it replaced with a
    neighbor. The gaps are those of ``camera.gaps`` that lost no frame. Problems
    outside the timed part change nothing, so once the timed part is known
    (``timed``, on the shared timeline: the camera's own clock plus ``offset``) only
    those inside it are reported.

    No step reads every depth image. ``calibration`` counts the ones the calibration
    needed and skipped; the calibration serves the whole recording. ``hands`` counts
    the ones the hand reconstruction needed and treated as empty
    (``Skeleton3D.unreadable_depth``, which does not record when they were taken).
    Both counts are reported whenever in the recording the images were taken.
    Unreadable images the test detector needed, and frames the camera lost, are
    reported with the test's notes and remarks (``pipeline.image_problems``).
    """
    times = np.asarray(table.get("times", []), dtype=float) + offset
    unread = np.zeros(len(times), dtype=bool)
    unread[table.get("stand_ins", [])] = True
    late = [(gap.start + offset, gap.end + offset) for gap in camera.gaps if not gap.lost]
    if timed:
        start, end = timed
        taken = (times >= start) & (times <= end)
        times, unread = times[taken], unread[taken]
        late = [(a, b) for a, b in late if b >= start and a <= end]
    issues = []
    if unread.any():
        issues.append(unreadable_frames_issue(int(unread.sum()), len(times), " taken during the timed part" if timed else ""))
    if late:
        issues.append(f"{'during the timed part ' if timed else ''}the video has gaps of up to {max(b - a for a, b in late):.2f} s in which "
                      "no frame was lost; times next to a gap are less exact")
    if calibration:
        issues.append(f"Of the depth images needed for the camera calibration, {calibration} could not be read and "
                      f"{'was' if calibration == 1 else 'were'} left out of it")
    if hands:
        issues.append(f"Of the depth images needed to place the hands, {hands} could not be read and "
                      f"{'was' if hands == 1 else 'were'} treated as showing nothing")
    return issues


def _camera_named(camera: dict) -> str:
    """How a sentence names a camera: by its serial number, which ``name_cameras`` later replaces with the name
    set in Settings."""
    return f"camera {camera['serial']}"


def name_cameras(result: dict, names: dict[str, str]) -> dict:
    """The result with each camera called by its name from Settings (``config.Settings.camera_names``).

    Stored results name every camera by its serial number ("camera 900000000001",
    "Camera 900000000001" on a label). A name chosen or changed later therefore shows
    at once on every recording, and no old name is left in stored results. Here each
    camera in the result, including those left out of the analysis, gets its name as
    "name" (None without one), and every sentence and label that refers to a named
    camera by serial number uses the name instead ("camera A"). What the clinician
    entered (the review) is never changed.
    """
    def listed(of: dict) -> list[dict]:
        return [*(of.get("cameras") or []), *((of.get("recording") or {}).get("left_out") or [])]

    named = {camera["serial"]: names.get(camera["serial"], "").strip() for camera in listed(result)}
    named = {serial: name for serial, name in named.items() if name}
    pattern = re.compile(r"\b([Cc]amera) (" + "|".join(map(re.escape, named)) + r")\b") if named else None

    def rename(value):
        if isinstance(value, str):
            return pattern.sub(lambda found: f"{found[1]} {named[found[2]]}", value) if pattern else value
        if isinstance(value, list):
            return [rename(item) for item in value]
        if isinstance(value, dict):
            return {key: item if key == "review" else rename(item) for key, item in value.items()}
        return value

    renamed = rename(result)
    for camera in listed(renamed):
        camera["name"] = named.get(camera["serial"])
    return renamed


def _why_kept(calibration: dict) -> str:
    """Why the single camera in use was the one kept, worded as the end of a sentence.

    Taken from what the calibration reported (geometry.calibrate.keep_one_camera); empty if it reported nothing."""
    kept = next((report["kept"] for report in (calibration.get("reports") or {}).values() if "kept" in report), None)
    if kept is None:
        return ""
    if kept["why"] == "table":
        return ": the hand confirmed the table in its view, and not in the other camera's"
    if kept["why"] == "hand":
        seconds = kept["hand_seconds"]
        own, other = seconds[kept["camera"]], max(value for serial, value in seconds.items() if serial != kept["camera"])
        # Whole seconds unless that would show the two as equal.
        digits = 0 if round(own) != round(other) else 1
        return f": it saw a hand for longer ({own:.{digits}f} s against {other:.{digits}f} s)"
    return ": both saw a hand for as long, and it is the reference camera"


def quality_panel(result: dict) -> dict:
    """Plain-language checks on how far this recording's results can be trusted.

    Each item has one of the four statuses used for values and one sentence a
    clinician can act on. The overall status is the worst among the items that affect
    the test score (``affects_score``) and the score's own status; it is "measured"
    when there is neither. An item that asks the clinician to do
    something (``asks``) is shown prominently, whether or not it affects the score,
    until the review answers it (``answered``).
    """
    items = []

    def add(key: str, label: str, status: str, text: str, affects_score: bool = True, asks: bool = False) -> None:
        items.append({"key": key, "label": label, "status": status, "text": text, "affects_score": affects_score, "asks": asks})

    cameras = result["cameras"]
    linked = [c for c in cameras if c["used_for_3d"]]
    alone = one_camera(result)
    grade = result["calibration"]["grade"]
    # How each camera in use was related to the reference camera, as the calibration reported it.
    reports = [report for serial, report in (result["calibration"].get("reports") or {}).items()
               if serial in {c["serial"] for c in linked}]
    borrowed = next((report for report in reports if "borrowed_from" in report), None)
    less_exact = "Positions are usable but less exact than usual."
    # With one camera this item says so, once for the recording. A test note that
    # repeats it is dropped in favor of this item (compare.restates_one_camera).
    left_out = result["recording"].get("left_out") or []
    if len(cameras) < 2 and left_out:
        named = _camera_named(left_out[0])
        add("cameras", "Cameras", ESTIMATED, f"{named[:1].upper()}{named[1:]} was left out of the analysis: {left_out[0]['why']}. "
            f"Only {_camera_named(cameras[0])} is used, so hand positions come from its depth sensor alone and are less exact.")
    elif len(cameras) < 2:
        add("cameras", "Cameras", ESTIMATED, "Only one camera was recorded. Hand positions come from its depth sensor alone and are less exact.")
    elif len(linked) < 2:
        kept = f"only {_camera_named(linked[0])} is used for 3D{_why_kept(result['calibration'])}" if linked else "neither is used for 3D"
        add("cameras", "Cameras", UNRELIABLE, f"The two cameras could not be related to each other in this recording, so {kept}. "
            "This happens when they never see the hand at the same time. Check that both cameras see the whole working area.", asks=True)
    elif borrowed:
        # Its note says which recording it came from and whether this one could check it.
        add("cameras", "Cameras", ESTIMATED, f"{borrowed['note']} {less_exact}")
    elif grade == "good":
        add("cameras", "Cameras", MEASURED, "Both cameras agree on where the hand is.")
    elif any("held_out_reprojection_px" in report and report["held_out_reprojection_px"] is None for report in reports):
        # Too few frames for the hold-out check: the grade comes from the fit alone (geometry.calibrate.grade).
        add("cameras", "Cameras", ESTIMATED, "The two cameras saw the hand together too briefly to check their relation on frames set aside "
            f"for the purpose, so it was checked only against the frames it was worked out from. {less_exact}")
    else:
        add("cameras", "Cameras", ESTIMATED, f"The two cameras agree only roughly on where the hand is. {less_exact}")
    said_of_cameras = items[0]

    if any(confirmed is False for confirmed in (result["calibration"].get("table_confirmed") or {}).values()):
        add("table", "Table", UNRELIABLE, "The flat surface taken for the table is not one the hand worked on, so it may be a wall or the "
            "floor. Heights above the table, and with them the reading of the test, may be wrong. Check that the cameras see the table top.",
            asks=True)

    for camera in cameras:
        name = f"Camera {camera['serial']}"
        for issue in camera["issues"]:
            add("frames", name, ESTIMATED, issue[:1].upper() + issue[1:] + ".", affects_score=False)
    for issue in result["recording"]["issues"]:
        add("clock", "Timing", ESTIMATED, issue)

    tested = result["tested_hand"]["index"]
    if tested is None:
        add("hand", "Hand tracking", UNAVAILABLE, "No hand was found in this recording.")
    else:
        hand = result["hands"][tested]
        trial = (result.get("task") or {}).get("trial") or {}
        t0, t1 = trial.get("start"), trial.get("end")
        runs = hand["tracking"]
        part = "timed part"
        if t0 is None or t1 is None:
            # A hand with no tracking at all reads as tracked for none of the recording.
            t0, t1, part = (runs[0][0], runs[-1][1], "recording") if runs else (0.0, 0.0, "recording")
        spans = {}
        for a, b, label in runs:
            overlap = max(0.0, min(b, t1) - max(a, t0))
            spans[label] = spans.get(label, 0.0) + overlap
        total = max(1e-9, t1 - t0)
        good = (spans.get("two cameras", 0.0) + spans.get("one camera", 0.0) + spans.get("interpolated", 0.0)) / total
        two = spans.get("two cameras", 0.0) / total
        # Tracked means the palm was located within the error the app draws as certain.
        # Each test reports for itself how long it went without the fingertips it reads.
        text = (f"The tested hand was tracked to within {UNCERTAIN_MM:g} mm for {100 * good:.0f}% of the {part}"
                + ("." if alone else f" ({100 * two:.0f}% by both cameras)."))
        status = MEASURED if good >= MEASURED_SHARE else ESTIMATED if good >= ESTIMATED_SHARE else UNRELIABLE
        if status != MEASURED:
            text += " Movement measures cover only the tracked part."
        add("hand", "Hand tracking", status, text, affects_score=False)
        # Left or right matters for comparing recordings, not for the score.
        # Once the clinician has chosen the hand, there is nothing left to ask.
        if result["tested_hand"].get("source") != "clinician":
            if hand["side_evidence"].get("agree") is False:
                add("side", "Left or right", ESTIMATED, "The shape of the hand and the detector disagree on whether this is a left or a right hand. "
                    "Please choose the hand.", affects_score=False, asks=True)
            elif result["tested_hand"].get("side") not in ("left", "right"):
                add("side", "Left or right", ESTIMATED, "Whether this is a left or a right hand could not be told. Please choose the hand.",
                    affects_score=False, asks=True)

    task = result.get("task") or {}
    helped = other_hands(task)
    if helped:
        add("other_hands", "Other hands", ESTIMATED, helped, affects_score=False, asks=True)
    hint, detected = result["recording"]["task_hint"], (task.get("selection") or {}).get("detected")
    if hint and detected and hint != detected and not result["review"].get("task"):
        add("task", "Test", ESTIMATED, f"The folder name says {hint} but the video looks like {detected}. Please confirm which test this is.",
            asks=True)
    # A test's note is about how the test was read, so it can change the score and
    # lowers the overall status. So does a check, which asks the clinician to look at
    # something in the video. A remark cannot change the score (for example, frames
    # lost in gaps too short to shift any moment of the test): it is shown but does
    # not lower the overall status. Without a test there is no score, and the note
    # says why. The check that asks which test the recording shows is answered by
    # choosing the test, so it shares the "task" key with the other item answered
    # that way.
    on_score = ESTIMATED if task.get("task") else UNAVAILABLE
    for check in task.get("checks", []):
        add("task" if check == WHICH_TEST else "task_check", "Test", on_score, check, asks=True)
    for note in task.get("notes", []):
        if not (alone and restates_one_camera(said_of_cameras, note)):
            add("task_note", "Test", on_score, note)
    for remark in task.get("remarks", []):
        add("task_note", "Test", ESTIMATED, remark, affects_score=False)

    # The recording as a whole is trusted no further than its score, and no further
    # than the worst of the checks that affect the score.
    scored = [i["status"] for i in items if i["affects_score"]]
    if (task.get("outcome") or {}).get("status"):
        scored.append(task["outcome"]["status"])
    return {"overall": worst(*scored) if scored else MEASURED, "items": items}


def other_hands(task: dict) -> str | None:
    """A request to check, in the video, what a hand other than the tested one did during the timed part.

    None when there is nothing to ask. ``task`` is what the test's detector wrote.

    Events that are not counted because another person's hand, or a hand other than
    the tested one, made them may have been help with the test if they fall in the timed
    part (or anywhere, while the timed part is unknown). Outside the timed part they
    were not help: usually an examiner is demonstrating, which the timeline and the
    list of attempts already show. A hand that is only in view is no reason to ask
    either; it is usually the patient's other hand at rest. Nothing is added where
    the test itself asks who did it (``tasks.ASK_WHO``), since that question covers
    another person's hand, or where a note or remark of the test already states how
    many events another hand made and why they do not count ("2 carries were made by
    another person's hand ...: listed, not counted.").
    """
    if any(check.endswith(ASK_WHO) for check in task.get("checks") or []):
        return None
    trial = task.get("trial") or {}
    start, end = trial.get("start"), trial.get("end")
    where = "on the timeline" if start is None and end is None else "in the timed part"
    why = Counter((event.get("evidence") or {}).get("why_not_counted") for event in task.get("events") or []
                  if (start is None or event["time"] >= start) and (end is None or event["time"] <= end))
    stated = [*task.get("notes", []), *task.get("remarks", [])]
    said = []
    for reason, whose in ((BY_ANOTHER_PERSON, "another person's hand"), (OTHER_HAND, "another hand than the one doing the test")):
        count = why[reason]
        if count and not any(text.startswith(f"{count} ") and reason in text for text in stated):
            one = count == 1
            said.append(f"{count} {'event' if one else 'events'} {where} {'was' if one else 'were'} made by {whose} and "
                        f"{'is' if one else 'are'} not counted.")
    return " ".join([*said, "Please check in the video whether another hand helped with the test."]) if said else None


def answered(quality: dict, review: dict) -> dict:
    """The quality panel with every request that ``review`` answers turned into a plain statement.

    A result keeps the panel it was built with until the test has been read again
    with the clinician's choice of hand or test. That happens a moment after the
    choice, or later if the new reading fails. The request is dropped as soon as the
    clinician has answered it. Until the new reading replaces the item, it stays in
    the panel as the facts it states, without the request (``compare.as_fact``).
    """
    items = []
    for item in quality["items"]:
        entry = ANSWERED_BY.get(item["key"])
        items.append({**item, "asks": False, "text": as_fact(item)} if entry and review.get(entry) else item)
    return {**quality, "items": items}
