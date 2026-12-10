"""The step runner, the calibration step's fallback to another recording of the same visit, and the files that the
task step and the measures step write."""

import dataclasses
import json
from datetime import timedelta
from types import SimpleNamespace

import numpy as np
import pytest

import synthetic
from synthetic import FRONT, NO_QUIRKS, OPEN, SIDE, WORK_CENTER, Hand, Quirks, detect, sway, write_recording
from ue_assess import measures, pipeline, results, tasks
from ue_assess.__main__ import main
from ue_assess.config import Settings, load_settings, settings_path
from ue_assess.geometry.calibrate import RigCalibration, table_from_camera
from ue_assess.geometry.plane import Plane
from ue_assess.io.data_folders import RecordingEntry, scan_data_folders
from ue_assess.io.recording import Gap, open_recording
from ue_assess.model import TaskResult, Trial, Value
from ue_assess.pipeline import StepFailed, process_recording, reopen_borrowers, step_calibration
from ue_assess.workspace import STEP_VERSION, STEPS, Workspace, read_json, write_json

REACH = (0.12, 0.10, 0.05)
MINUTE_MS = 60_000.0
# The side camera's detector finds the hand during half a second only: too little
# to relate the cameras from that recording alone.
BLIND = ((0.0, 2.0), (2.5, 99.0))
# How much later than the truth the side camera's time stamps read throughout a visit.
SIDE_LAG_S = 0.03
HAND_CHANGED = "because the hand entered for this recording changed after it last ran"


def use_data_folder(data):
    stored = json.loads(settings_path().read_text())
    stored["data_folders"] = [str(data)]
    settings_path().write_text(json.dumps(stored))
    return load_settings()


def write_visit(tmp_path, blind, monkeypatch=None, blind_camera=SIDE):
    """Two recordings of one patient five minutes apart, and their hand detections.

    Both cameras see the hand throughout, except in recording number ``blind``,
    where the detector of camera ``blind_camera`` finds it for half a second. With
    ``monkeypatch`` given, the side camera stood 5 cm further along the table
    during the first recording, at the same height and tilt, so that only the hand
    can tell that it moved.
    """
    data = tmp_path / "data"
    hand = Hand("right", sway(WORK_CENTER, REACH, 3.0), **OPEN)
    original = synthetic._RIG[SIDE]
    truths = []
    for n in (0, 1):
        if monkeypatch is not None:
            moved = dataclasses.replace(original, position=(original.position[0] + 0.05, *original.position[1:]))
            monkeypatch.setitem(synthetic._RIG, SIDE, moved if n == 0 else original)
        truths.append(write_recording(data / "P1" / "9HPT" / f"recording_{n}", (hand,), frames=180,
                                      quirks=Quirks(timestamp_lag_s={SIDE: SIDE_LAG_S}), epoch_ms=1.7723e12 + n * 5 * MINUTE_MS))
    settings = use_data_folder(data)
    entries = scan_data_folders(settings.data_roots())[0].recordings
    for n, (truth, entry) in enumerate(zip(truths, entries)):
        ws = workspace_of(settings, entry)
        ws.folder.mkdir(parents=True)
        for serial in (FRONT, SIDE):
            detect(truth, serial, pixel_noise=1.0, missing=BLIND if (n == blind and serial == blind_camera) else ()).save(ws.hands(serial))
    return settings, entries, truths


@pytest.fixture
def visit(tmp_path):
    """A visit whose second recording cannot relate its cameras by itself."""
    return write_visit(tmp_path, blind=1)


def workspace_of(settings, entry):
    return Workspace.for_recording(settings.library, entry.patient, entry.id)


def calibrate(settings, entry):
    """Run the calibration step, and mark it done as the runner does."""
    ws = workspace_of(settings, entry)
    message = step_calibration(open_recording(entry.folder), ws, settings, lambda step, fraction: None, entry)
    ws.mark("calibration", "done", message)
    return RigCalibration.load(ws.path("calibration.json")), message


def run_batch(settings, entries):
    """Calibrate the recordings in the given order, then those this reopens, as a batch run does.

    Returns the names of the recordings in the order their calibration ran.
    """
    calibrated, waiting = [], list(entries)
    while waiting:
        entry = waiting.pop(0)
        if workspace_of(settings, entry).step_state("calibration") != "done":
            calibrated.append(entry.name)
        process_recording(entry, settings, only=("calibration",), on_reopen=waiting.append)
    return calibrated


def test_a_recording_that_cannot_relate_its_cameras_borrows_from_the_same_visit(visit):
    settings, (first, second), truths = visit
    rig_first, _ = calibrate(settings, first)
    assert rig_first.unlinked == [] and rig_first.reports[SIDE]["grade"] == "good"

    rig, message = calibrate(settings, second)
    report = rig.reports[SIDE]
    assert rig.unlinked == []
    assert report["method"] == "another recording of the same visit" and report["borrowed_from"] == first.name
    assert list(report["lenders_considered"]) == [first.id]
    # Never better than fair, and the app is told where it came from.
    assert report["grade"] == "fair" and "5 min earlier" in report["note"]
    # The borrowed relation was checked against the half second this recording does offer.
    assert report["frames"] > 0 and report["reprojection_px"] < 3.0
    true_pose = truths[1].cameras[SIDE].world_from_color
    assert np.linalg.norm(rig.world_from_camera[SIDE].t - true_pose.t) < 0.004
    # The side camera's clock offset comes with the relation: its times are moved
    # back by the lag of its time stamps.
    assert rig_first.time_offset_s[SIDE] == pytest.approx(-SIDE_LAG_S, abs=0.003)
    assert rig.time_offset_s[SIDE] == rig_first.time_offset_s[SIDE]
    assert "another recording of the same visit" in message


def test_nothing_is_borrowed_from_a_recording_made_with_a_camera_standing_differently(visit):
    settings, (first, second), _ = visit
    calibrate(settings, first)
    # Pretend the side camera was a centimeter higher during the first recording.
    path = workspace_of(settings, first).path("calibration.json")
    stored = json.loads(path.read_text())
    stored["table_plane"][SIDE]["d"] += 0.01
    path.write_text(json.dumps(stored))

    rig, _ = calibrate(settings, second)
    assert rig.unlinked == [SIDE] and rig.reports[SIDE]["grade"] == "poor"


def test_nothing_is_borrowed_from_a_recording_that_borrowed_itself_or_from_another_day(visit):
    settings, (first, second), _ = visit
    calibrate(settings, first)
    # A day later the cameras may have been set up again, however similar their positions.
    next_day = dataclasses.replace(second, started_at=second.started_at + timedelta(days=1))
    rig, _ = calibrate(settings, next_day)
    assert rig.unlinked == [SIDE] and rig.reports[SIDE]["lenders_considered"] == {}

    path = workspace_of(settings, first).path("calibration.json")
    stored = json.loads(path.read_text())
    stored["reports"][SIDE]["borrowed_from"] = "somewhere else"
    path.write_text(json.dumps(stored))
    rig, _ = calibrate(settings, second)
    assert rig.unlinked == [SIDE]


def test_a_relation_that_this_recordings_hand_contradicts_is_refused_once_and_for_all(tmp_path, monkeypatch):
    settings, (first, second), _ = write_visit(tmp_path, blind=1, monkeypatch=monkeypatch)
    assert run_batch(settings, [first, second]) == [first.name, second.name]
    rig = RigCalibration.load(workspace_of(settings, second).path("calibration.json"))
    # The side camera kept its height and tilt, so only the half second of hand the
    # second recording shows can prove that it was elsewhere.
    assert rig.unlinked == [SIDE] and rig.reports[SIDE]["grade"] == "poor"
    assert list(rig.reports[SIDE]["lenders_considered"]) == [first.id]
    # The refusal is remembered: the first recording offers nothing new.
    assert reopen_borrowers(first, settings) == []


def test_borrowing_does_not_depend_on_which_recording_of_the_visit_is_processed_first(tmp_path):
    # Here the earlier recording cannot relate its cameras, so a batch run that goes
    # oldest first calibrates it before the recording it can borrow from.
    settings, (first, second), _ = write_visit(tmp_path, blind=0)
    assert run_batch(settings, [first, second]) == [first.name, second.name, first.name]
    rig = RigCalibration.load(workspace_of(settings, first).path("calibration.json"))
    report = rig.reports[SIDE]
    assert rig.unlinked == [] and report["grade"] == "fair"
    assert report["borrowed_from"] == second.name and "5 min later" in report["note"]
    assert RigCalibration.load(workspace_of(settings, second).path("calibration.json")).reports[SIDE]["grade"] == "good"
    assert run_batch(settings, [first, second]) == []

    # Calibrating the lender again measures the same relation and reopens nothing,
    # so two recordings never send each other back and forth.
    reopened = []
    process_recording(second, settings, force_from="calibration", only=("calibration",), on_reopen=reopened.append)
    assert reopened == []
    # A relation the borrower has not considered sends it back to calibration.
    path = workspace_of(settings, first).path("calibration.json")
    stored = json.loads(path.read_text())
    stored["reports"][SIDE]["lenders_considered"][second.id] = "a relation measured before"
    path.write_text(json.dumps(stored))
    assert reopen_borrowers(second, settings) == [first]
    assert workspace_of(settings, first).step_state("calibration") == "waiting"


def test_a_recording_whose_reference_camera_saw_too_little_keeps_the_other_until_the_visit_can_lend(tmp_path):
    settings, (first, second), _ = write_visit(tmp_path, blind=0, blind_camera=FRONT)
    rig, message = calibrate(settings, first)
    ws = workspace_of(settings, first)
    assert rig.reference == SIDE and rig.unlinked == [FRONT] and rig.reports[FRONT]["kept"]["camera"] == SIDE
    assert message.endswith(f"only {SIDE} is used")
    # Keeping another camera than the one asked for is no reason to calibrate again.
    assert read_json(ws.path("calibration.json"))["settings_read"] == {"reference": FRONT}
    assert pipeline.older_than_settings(ws, settings) is None
    # Once the other recording of the visit is calibrated it can lend its relation, and the first recording is
    # measured from the reference asked for again.
    assert run_batch(settings, [second]) == [second.name, first.name]
    rig = RigCalibration.load(ws.path("calibration.json"))
    assert rig.reference == FRONT and rig.unlinked == [] and rig.reports[SIDE]["borrowed_from"] == second.name
    assert run_batch(settings, [first, second]) == []


def only_the_calibration_runs(settings, entry, monkeypatch):
    """The steps before the calibration marked done, as the visit has its hand detections, and those after it, which a
    change of the reference camera sends back too, made instant."""
    ws = workspace_of(settings, entry)
    for step in ("video", "hands"):
        ws.mark(step, "done")
    for step in ("skeleton", "task", "measures"):
        monkeypatch.setitem(pipeline.STEP_FUNCTIONS, step, lambda *args: "stood in for")


def test_a_change_of_reference_camera_in_settings_sends_the_calibration_back(visit, monkeypatch):
    settings, (first, _), _ = visit
    only_the_calibration_runs(settings, first, monkeypatch)
    process_recording(first, settings)
    ws = workspace_of(settings, first)
    assert read_json(ws.path("calibration.json"))["settings_read"] == {"reference": FRONT}
    assert pipeline.older_than_settings(ws, settings) is None
    # A reference that is not one of the recording's cameras leaves the default, the serial number that sorts first.
    assert pipeline.older_than_settings(ws, dataclasses.replace(settings, reference_camera="123")) is None
    moved = dataclasses.replace(settings, reference_camera=SIDE)
    assert pipeline.older_than_settings(ws, moved) == "calibration"
    told = []
    process_recording(first, moved, only=("task",), notice=told.append)
    assert told == ["calibration runs again because the reference camera chosen in Settings changed after it last ran."]
    assert all(ws.step_state(step) == "done" for step in STEPS)
    assert ws.status()["calibration"]["message"].startswith("Run again because the reference camera chosen in Settings changed")
    assert RigCalibration.load(ws.path("calibration.json")).reference == SIDE and pipeline.older_than_settings(ws, moved) is None
    # A calibration written before the reference could be chosen counts as asked for the one it has.
    path = ws.path("calibration.json")
    stored = json.loads(path.read_text())
    del stored["settings_read"]
    path.write_text(json.dumps(stored))
    assert pipeline.older_than_settings(ws, moved) is None and pipeline.older_than_settings(ws, settings) == "calibration"


def test_the_times_entered_on_the_timeline_keep_their_moments_when_the_reference_camera_changes(visit, monkeypatch):
    settings, (first, _), truths = visit
    only_the_calibration_runs(settings, first, monkeypatch)
    process_recording(first, settings)
    ws = workspace_of(settings, first)
    ws.save_review({"trial_start_s": 1.0, "trial_end_s": 2.0, "marks": [{"t": 1.5, "label": "regrasp"}], "note": "tired"})
    process_recording(first, dataclasses.replace(settings, reference_camera=SIDE))
    review = ws.review()
    # The timeline now follows SIDE's clock, whose time stamps read SIDE_LAG_S late: the same moments read that much later.
    later = {key: truths[0].scene_time(FRONT, value) - truths[0].cameras[SIDE].scene_minus_recording_s
             for key, value in (("trial_start_s", 1.0), ("trial_end_s", 2.0), ("mark", 1.5))}
    assert later["trial_start_s"] == pytest.approx(1.0 + SIDE_LAG_S)
    assert review["trial_start_s"] == pytest.approx(later["trial_start_s"], abs=0.003)
    assert review["trial_end_s"] == pytest.approx(later["trial_end_s"], abs=0.003)
    assert review["marks"][0]["t"] == pytest.approx(later["mark"], abs=0.003) and review["marks"][0]["label"] == "regrasp"
    assert review["note"] == "tired" and review["timeline_camera"] == SIDE
    # And back to where they were, although each calibration measured the offset from its own reference camera: the
    # times are moved by the mean of the two measurements both ways, so changing the reference back and forth never
    # shifts them.
    for _ in range(2):
        process_recording(first, settings)
        review = ws.review()
        assert review["timeline_camera"] == FRONT
        assert [review["trial_start_s"], review["trial_end_s"], review["marks"][0]["t"]] == pytest.approx([1.0, 2.0, 1.5], abs=1e-9)
        process_recording(first, dataclasses.replace(settings, reference_camera=SIDE))
        assert ws.review()["timeline_camera"] == SIDE


def test_a_marked_span_moves_as_a_whole_when_the_reference_camera_changes():
    review = {"trial_start_s": 1.0, "trial_end_s": None, "note": "tired",
              "marks": [{"t": 1.5, "t_end": 2.25, "label": "regrasp", "kind": "grasp"}, {"t": 3.0, "label": "drop"}, {"t": 0.002, "t_end": 0.4, "label": ""}]}
    moved = pipeline._moved_review(review, 0.007, SIDE)
    assert moved["marks"][0] == {"t": pytest.approx(1.507), "t_end": pytest.approx(2.257), "label": "regrasp", "kind": "grasp"}
    assert moved["marks"][0]["t_end"] - moved["marks"][0]["t"] == pytest.approx(0.75)
    # A mark of one moment gets no end, and nothing else the clinician entered is touched.
    assert moved["marks"][1] == {"t": pytest.approx(3.007), "label": "drop"}
    assert (moved["trial_start_s"], moved["trial_end_s"], moved["note"], moved["timeline_camera"]) == (pytest.approx(1.007), None, "tired", SIDE)
    # Moved the other way and back, a span is where it was; no time falls before zero.
    back = pipeline._moved_review(moved, -0.007, FRONT)
    assert [(mark["t"], mark.get("t_end")) for mark in back["marks"]] == [pytest.approx((1.5, 2.25)), (pytest.approx(3.0), None), pytest.approx((0.002, 0.4))]
    early = pipeline._moved_review(review, -0.01, SIDE)["marks"][2]
    assert (early["t"], early["t_end"]) == (0.0, pytest.approx(0.39))
    # A span that would end at zero as well keeps its length: one without length could not be stored again.
    gone = pipeline._moved_review({"marks": [{"t": 0.001, "t_end": 0.006, "label": ""}]}, -0.01, SIDE)["marks"][0]
    assert (gone["t"], gone["t_end"]) == (0.0, pytest.approx(0.005))
    assert review["marks"][0] == {"t": 1.5, "t_end": 2.25, "label": "regrasp", "kind": "grasp"}  # the review given is not changed


def test_times_on_a_clock_that_cannot_be_related_to_the_new_one_are_kept_and_the_clinician_is_asked(tmp_path):
    ws = Workspace(tmp_path / "results")
    plane = Plane(np.array([0.0, -0.6, -0.8]), 0.45)

    def alone(kept, other):
        """A calibration that could relate neither camera to the other and kept ``kept``."""
        return RigCalibration(reference=kept, world_from_camera={kept: table_from_camera(plane), other: table_from_camera(plane)},
                              table_plane={kept: plane, other: plane}, time_offset_s={kept: 0.0, other: 0.0},
                              reports={other: {"grade": "poor"}}, unlinked=[other])

    ws.save_review({"trial_start_s": 1.0, "trial_end_s": 2.0, "note": "tired"})
    pipeline.move_review_times(ws, alone(FRONT, SIDE), alone(SIDE, FRONT), clock_shared=False)
    assert ws.review() == {"trial_start_s": 1.0, "trial_end_s": 2.0, "note": "tired", "timeline_camera": FRONT}
    assert pipeline.timeline_check(ws.review(), alone(SIDE, FRONT)) == (
        f"The start and end of the trial were entered on the clock of camera {FRONT}, which this analysis could not relate to the clock it "
        f"follows, that of camera {SIDE}. Please check them on the timeline.")
    # Cameras on the computer's shared clock differ only by the time each takes to deliver a picture.
    ws.save_review({"trial_start_s": 1.0, "trial_end_s": 2.0})
    pipeline.move_review_times(ws, alone(FRONT, SIDE), alone(SIDE, FRONT), clock_shared=True)
    assert ws.review() == {"trial_start_s": 1.0, "trial_end_s": 2.0, "timeline_camera": SIDE}
    assert pipeline.timeline_check(ws.review(), alone(SIDE, FRONT)) is None
    # A review without times is left as it is.
    ws.save_review({"note": "tired"})
    pipeline.move_review_times(ws, alone(FRONT, SIDE), alone(SIDE, FRONT), clock_shared=False)
    assert ws.review() == {"note": "tired"}


@pytest.mark.parametrize("fps, asked, used", [(60.0, 2, 2), (60.0, 1, 1), (30.0, 2, 1), (30.0, 1, 1)])
def test_frames_are_skipped_only_as_far_as_the_movement_measures_allow(tmp_path, fps, asked, used):
    # Skipping every other frame of a camera that records 30 a second would leave the hand's position known 15
    # times a second, too seldom for any movement measure.
    truth = write_recording(tmp_path / "rec", frames=12, fps=fps, scale=0.25, quirks=NO_QUIRKS)
    camera = open_recording(truth.folder).cameras[FRONT]
    assert pipeline.frame_stride(dataclasses.replace(load_settings(), frame_stride=asked), camera) == used


def test_a_missing_apparatus_is_explained_differently_once_the_clinician_has_named_the_test():
    note, check = pipeline.no_apparatus(None)
    assert note == "No test apparatus was recognized on the table." and "which test the recording shows" in check
    note, check = pipeline.no_apparatus("BBT")
    assert "Box and Blocks Test" in note and check == "Please check that both cameras see the whole apparatus."
    # A sentence is a note or a check, never both.
    assert "check" not in note.lower()


# ---------------------------------------------------------------------------
# What the reading of the test and the measures write
# ---------------------------------------------------------------------------

REVIEW = {"task": "FDT", "hand": "left", "trial_start_s": 1.0, "trial_end_s": 20.0, "penalties": {"supination": 0, "board_touch": 1, "drop": 0},
          "clinician_score": {"value": 21.0, "unit": "s", "method": "stopwatch"}, "note": "tired", "marks": [], "reviewer": "RN"}


@pytest.fixture
def quick_steps(tmp_path, monkeypatch):
    """The task and measures steps, with the files they read stood in for. The side camera took a depth image every
    tenth of a second, and those taken at 0.3 s and 0.8 s cannot be read. Returns a function that runs a step and gives
    what it wrote, and the detector's result, which has no timed part."""
    monkeypatch.setattr(pipeline.RigCalibration, "load", lambda path: SimpleNamespace(time_offset_s={}))
    monkeypatch.setattr(pipeline.Skeleton3D, "load", lambda path: "skeleton")
    side = SimpleNamespace(depth_time=0.1 * np.arange(10), color_time=0.1 * np.arange(10), gaps=[])
    monkeypatch.setattr(pipeline, "TableScene", lambda recording, rig: SimpleNamespace(unreadable_color={SIDE: set()},
                                                                                       unreadable_depth={SIDE: {3, 8}}, cameras={SIDE: side}))
    result = TaskResult(task="FDT", apparatus={}, events=[], trial=Trial(None, None), outcome_label="Time to turn all pegs",
                        outcome=Value.missing("s", "No peg was seen being lifted or turned."), notes=["A note of the detector."],
                        remarks=["A remark of the detector."])
    monkeypatch.setattr(tasks, "identify", lambda scene, skeleton, hint, chosen: ("FDT", {"score": 0.9}, {"source": "detected"}))
    monkeypatch.setattr(tasks, "analyze", lambda *args: result)
    monkeypatch.setattr(measures, "compute", lambda skeleton, task, review: {"measures": [], "curves": {}})
    monkeypatch.setattr(results, "assemble", lambda entry, recording, ws: {"measures": []})
    ws = Workspace(tmp_path / "results")
    ws.folder.mkdir()
    ws.save_review(REVIEW)
    entry = RecordingEntry(id="rec-0a1b2c", patient="P1", folder=tmp_path / "rec", name="rec", cameras=(FRONT, SIDE), started_at=None,
                           duration_s=None, task_hint="FDT", path_hint="FDT")

    def run(step):
        pipeline.STEP_FUNCTIONS[step](SimpleNamespace(clock_shared=False), ws, Settings(), lambda step, fraction: None, entry)
        return read_json(ws.path(f"{step}.json"))
    return run, result


def test_the_reading_of_the_test_and_the_measures_keep_the_entries_of_the_review_they_read(quick_steps):
    run, _ = quick_steps
    written = run("task")
    assert written["review_read"] == {key: REVIEW[key] for key in ("task", "hand", "trial_start_s", "trial_end_s", "penalties")}
    assert run("measures")["review_read"] == {key: REVIEW[key] for key in ("task", "hand", "trial_start_s", "trial_end_s")}


def test_trial_times_on_a_clock_the_analysis_could_not_relate_to_its_own_are_asked_about(quick_steps, tmp_path, monkeypatch):
    run, _ = quick_steps
    monkeypatch.setattr(pipeline.RigCalibration, "load", lambda path: SimpleNamespace(time_offset_s={}, reference=SIDE, linked=[SIDE]))
    assert run("task")["checks"] == []
    Workspace(tmp_path / "results").save_review({**REVIEW, "timeline_camera": FRONT})
    assert run("task")["checks"] == [pipeline.timeline_check({**REVIEW, "timeline_camera": FRONT}, SimpleNamespace(reference=SIDE))]
    Workspace(tmp_path / "results").save_review({**REVIEW, "timeline_camera": SIDE})
    assert run("task")["checks"] == []


def test_the_measures_step_says_how_many_measures_and_joint_angles_the_result_holds(quick_steps, monkeypatch, tmp_path):
    ws = Workspace(tmp_path / "results")
    held = {"measures": [{"key": "peak_speed", "group": "Movement"}, {"key": "cycle_time", "group": "Timing"},
                         {"key": "rom_palm_turn_min", "group": "Range of motion"}, {"key": "rom_palm_turn_max", "group": "Range of motion"}],
            "rom": {"joints": [{"key": "palm_turn"}]}}
    monkeypatch.setattr(results, "assemble", lambda entry, recording, ws: held)
    # A joint's lowest and highest are listed with the measures; they are counted once, as a joint angle.
    assert pipeline.step_measures(None, ws, None, None, None) == "2 measures, 1 joint angles"
    monkeypatch.setattr(results, "assemble", lambda entry, recording, ws: {"measures": held["measures"][:2], "rom": {"joints": []}})
    assert pipeline.step_measures(None, ws, None, None, None) == "2 measures"


def test_trial_times_saved_on_a_result_older_than_the_calibration_are_moved_before_the_test_is_read(quick_steps, tmp_path, monkeypatch):
    # The calibration with the new reference camera has run, but the result on screen was still the one before it when
    # the clinician set the trial, so the times follow the old reference's clock.
    run, _ = quick_steps
    rig = SimpleNamespace(time_offset_s={FRONT: 0.25, SIDE: 0.0}, reference=SIDE, linked=[FRONT, SIDE])
    monkeypatch.setattr(pipeline.RigCalibration, "load", lambda path: rig)
    ws = Workspace(tmp_path / "results")
    ws.save_review({**REVIEW, "timeline_camera": FRONT})
    written = run("task")
    assert written["checks"] == []
    assert {key: ws.review()[key] for key in ("trial_start_s", "trial_end_s", "timeline_camera", "note")} == {
        "trial_start_s": 1.25, "trial_end_s": 20.25, "timeline_camera": SIDE, "note": "tired"}
    assert written["review_read"]["trial_start_s"] == 1.25


def test_images_that_could_not_be_read_join_the_detectors_notes_and_remarks_without_changing_them(quick_steps):
    run, result = quick_steps
    # While no timed part is known, both images can have changed what was found.
    said = "Of the depth images needed to read the test, 2 taken by camera 900000000002 could not be read and were treated as showing nothing."
    for _ in range(2):
        written = run("task")
        assert written["notes"] == ["A note of the detector.", said] and written["remarks"] == ["A remark of the detector."]
    assert result.notes == ["A note of the detector."]
    # The image taken during the timed part is noted; the one taken outside it changes nothing and is not reported.
    result.trial = Trial(0.25, 0.5, status="completed")
    written = run("task")
    assert written["notes"] == ["A note of the detector.", "Of the depth images needed to read the test, 1 taken by camera 900000000002 during the "
                                "timed part could not be read and was treated as showing nothing."]
    assert written["remarks"] == ["A remark of the detector."] and result.remarks == ["A remark of the detector."]


def test_color_images_that_could_not_be_read_are_told_only_in_the_timed_part(quick_steps, monkeypatch):
    run, result = quick_steps
    side = pipeline.TableScene(None, None).cameras[SIDE]
    monkeypatch.setattr(pipeline, "TableScene", lambda recording, rig: SimpleNamespace(unreadable_color={SIDE: {4, 9}},
                                                                                       unreadable_depth={SIDE: set()}, cameras={SIDE: side}))
    result.trial = Trial(0.25, 0.5, status="completed")
    written = run("task")
    assert written["notes"] == ["A note of the detector.", "Of the color images needed to read the test, 1 taken by camera 900000000002 during "
                                "the timed part could not be read and was left out."]
    assert written["remarks"] == ["A remark of the detector."]


def test_frames_a_camera_dropped_bear_on_the_score_in_the_timed_part_and_are_not_told_outside_it(quick_steps, monkeypatch):
    run, result = quick_steps
    side = pipeline.TableScene(None, None).cameras[SIDE]
    # The camera takes 10 frames a second, so a single lost frame leaves the frames either side 0.2 s apart.
    side.gaps[:] = [Gap("color", 0.2, 0.4, 1), Gap("color", 0.6, 0.9, 2), Gap("depth", 0.85, 1.05, 1)]
    unreadable = "Of the depth images needed to read the test, 2 taken by camera 900000000002 could not be read and were treated as showing nothing."
    # While no timed part is known, every gap may have changed what was found. A camera's two streams are reported together.
    written = run("task")
    assert written["notes"] == ["A note of the detector.", unreadable, "Camera 900000000002 dropped 3 color frames and 1 depth frame."]
    # A gap that reaches into the timed part affects the score; the other changes nothing.
    result.trial = Trial(0.7, 0.9, status="completed")
    written = run("task")
    assert written["notes"][-1] == "Camera 900000000002 dropped 2 color frames and 1 depth frame during the timed part."
    assert written["remarks"] == ["A remark of the detector."]
    # Where no frame counter provides the number, it is approximate.
    side.gaps[:] = [Gap("color", 0.6, 1.1, 4, counted=False)]
    assert run("task")["notes"][-1] == ("Camera 900000000002 lost about 4 color frames during the timed part; times next to where they were lost "
                                        "are less exact.")
    # On the timeline the cameras share: the side camera's clock ran 0.5 s ahead of it, which moves a gap at 1.2 s by its
    # clock into the timed part, and its images taken at 0.3 s and 0.8 s by its clock out of it.
    monkeypatch.setattr(pipeline.RigCalibration, "load", lambda path: SimpleNamespace(time_offset_s={SIDE: -0.5}))
    side.gaps[:] = [Gap("color", 1.2, 1.4, 1)]
    written = run("task")
    assert written["notes"] == ["A note of the detector.", "Camera 900000000002 dropped 1 color frame during the timed part."]
    assert written["remarks"] == ["A remark of the detector."]


@pytest.mark.parametrize("rate, lost, bears", [(30, 2, False), (30, 3, True), (60, 5, False), (60, 6, True), (15, 1, True)])
def test_a_gap_in_the_timed_part_bears_on_the_score_only_when_longer_than_a_tenth_of_a_second(quick_steps, rate, lost, bears):
    run, result = quick_steps
    side = pipeline.TableScene(None, None).cameras[SIDE]
    # Time stamps slightly off the frame period, as cameras produce them.
    side.color_time = side.depth_time = np.arange(0.0, 3.0, 1.0 / rate) + 0.0004 * np.sin(np.arange(3 * rate))
    side.gaps[:] = [Gap("color", 1.0, 1.0 + (lost + 1) / rate + 0.0007, lost)]
    result.trial = Trial(0.9, 2.5, status="completed")
    written = run("task")
    dropped = f"Camera 900000000002 dropped {lost} color {'frame' if lost == 1 else 'frames'} during the timed part"
    note, remark = [f"{dropped}."], [f"{dropped}, in a gap of a tenth of a second or less."]
    assert (written["notes"][1:], written["remarks"][1:]) == ((note, []) if bears else ([], remark))


def test_a_gap_that_frames_coming_late_made_longer_than_its_lost_frames_bears_on_the_score(quick_steps):
    run, result = quick_steps
    side = pipeline.TableScene(None, None).cameras[SIDE]
    side.color_time = side.depth_time = np.arange(0.0, 3.0, 1.0 / 30)
    # 2 frames were lost, and those after them came late: the frames either side
    # of the gap are 0.3 s apart by their times, which the reading of the test goes by.
    side.gaps[:] = [Gap("color", 1.0, 1.3, 2, counted=False)]
    result.trial = Trial(0.9, 2.5, status="completed")
    written = run("task")
    assert written["notes"][1:] == ["Camera 900000000002 lost about 2 color frames during the timed part; times next to where they were lost "
                                    "are less exact."]
    assert written["remarks"][1:] == []


def test_frames_lost_in_short_and_long_gaps_are_told_apart(quick_steps):
    run, result = quick_steps
    side = pipeline.TableScene(None, None).cameras[SIDE]
    # Depth comes at half the rate of color, so a single lost depth frame leaves a longer gap.
    side.color_time, side.depth_time = np.arange(0.0, 3.0, 1.0 / 30), np.arange(0.0, 3.0, 1.0 / 15)
    # A gap in which no frame was lost is reported with the camera's issues
    # (results.assemble).
    side.gaps[:] = [Gap("color", 1.0, 1.0 + 2 / 30, 1), Gap("color", 1.5, 1.5 + 3 / 30, 2), Gap("color", 2.0, 2.0 + 5 / 30, 4),
                    Gap("depth", 2.0, 2.0 + 2 / 15, 1), Gap("color", 2.3, 2.4, 0, counted=False)]
    result.trial = Trial(0.9, 2.5, status="completed")
    written = run("task")
    assert written["notes"][1:] == ["Camera 900000000002 dropped 4 color frames and 1 depth frame during the timed part."]
    assert written["remarks"][1:] == ["Camera 900000000002 dropped 3 color frames during the timed part, in gaps of a tenth of a second or less."]


def test_without_an_apparatus_the_review_read_is_kept_all_the_same(quick_steps, monkeypatch):
    run, _ = quick_steps
    monkeypatch.setattr(tasks, "identify", lambda scene, skeleton, hint, chosen: ("FDT", None, {"source": "clinician"}))
    written = run("task")
    assert written["task"] is None and written["review_read"]["task"] == "FDT"
    note, check = pipeline.no_apparatus("FDT")
    assert written["checks"] == [check] and written["notes"][0] == note


def test_a_review_saved_while_a_step_runs_is_not_kept_as_the_one_it_read(quick_steps, tmp_path, monkeypatch):
    run, result = quick_steps
    ws = Workspace(tmp_path / "results")
    # The clinician enters the other hand while the test is being read, and again while the measures are computed.
    changed = {**REVIEW, "hand": "right"}
    monkeypatch.setattr(tasks, "analyze", lambda *args: ws.save_review(changed) or result)
    assert run("task")["review_read"]["hand"] == "left"
    assert pipeline.older_than_review(ws) == "task"
    ws.save_review(REVIEW)
    monkeypatch.setattr(measures, "compute", lambda skeleton, task, review: ws.save_review(changed) or {"measures": [], "curves": {}})
    assert run("measures")["review_read"]["hand"] == "left"


def test_a_file_that_does_not_say_what_it_read_counts_as_read_with_another_review(tmp_path):
    ws = Workspace(tmp_path / "results")
    ws.folder.mkdir()
    ws.save_review({"note": "tired"})
    assert pipeline.older_than_review(ws) is None
    # Written by a version of the software that did not keep the review it read.
    write_json(ws.path("task.json"), {"task": "9HPT", "notes": []})
    assert pipeline.older_than_review(ws) == "task"
    write_json(ws.path("task.json"), {"task": "9HPT", "review_read": pipeline.review_read(ws.review(), "task")})
    write_json(ws.path("measures.json"), {"measures": []})
    assert pipeline.older_than_review(ws) == "measures"


# ---------------------------------------------------------------------------
# The step runner, with stand-in steps that only record that they ran
# ---------------------------------------------------------------------------


@pytest.fixture
def runner(tmp_path, monkeypatch):
    # The stand-in steps never look at the frames, so a few small ones will do.
    data = tmp_path / "data"
    write_recording(data / "P1" / "9HPT" / "recording_0", frames=6, scale=0.25, quirks=NO_QUIRKS)
    settings = use_data_folder(data)
    (entry,) = scan_data_folders(settings.data_roots())[0].recordings
    ran = []

    def step(name):
        def run(recording, ws, settings, progress, *entry):
            ran.append(name)
            if name == "skeleton" and getattr(run, "fail", False):
                raise ValueError("no hand")
            if name in pipeline.REVIEW_READ:
                # As the real steps do, the reading of the test and the measures keep the review they read.
                write_json(ws.path(f"{name}.json"), {"review_read": pipeline.review_read(ws.review(), name)})
            return f"{name} ok"
        return run

    steps = {name: step(name) for name in STEPS}
    monkeypatch.setattr(pipeline, "STEP_FUNCTIONS", steps)
    return settings, entry, ran, steps


def test_steps_run_once_and_are_skipped_when_done(runner):
    settings, entry, ran, _ = runner
    seen = []
    ws = process_recording(entry, settings, progress=lambda step, fraction: seen.append((step, fraction)))
    assert ran == list(STEPS)
    # The observer is told when each step begins, including steps that report no progress of their own.
    assert seen == [(step, 0.0) for step in STEPS]
    assert all(ws.step_state(step) == "done" for step in STEPS)
    # With nothing left to do the recording is not even opened, so a drive that has
    # since been unplugged makes no difference.
    (entry.folder / FRONT / "calibration.json").write_text("{")
    process_recording(entry, settings)
    assert ran == list(STEPS)  # nothing ran again


def test_a_step_done_by_older_code_is_redone_with_everything_after_it(runner):
    settings, entry, ran, _ = runner
    ws = process_recording(entry, settings)
    status = ws.status()
    status["hands"]["version"] = STEP_VERSION["hands"] - 1
    write_json(ws.status_path, status)
    del ran[:]
    ws = process_recording(entry, settings)
    assert ran == ["hands", "calibration", "skeleton", "task", "measures"]
    assert all(ws.step_state(step) == "done" for step in STEPS)


def test_redoing_a_step_redoes_everything_after_it(runner):
    settings, entry, ran, _ = runner
    process_recording(entry, settings)
    del ran[:]
    process_recording(entry, settings, force_from="skeleton")
    assert ran == ["skeleton", "task", "measures"]


def test_redoing_only_one_step_leaves_the_later_ones_waiting_not_done(runner):
    settings, entry, ran, _ = runner
    process_recording(entry, settings)
    ws = process_recording(entry, settings, force_from="calibration", only=("calibration",))
    assert ws.step_state("calibration") == "done"
    # What was built on the old calibration is not offered as current.
    assert [ws.step_state(step) for step in ("skeleton", "task", "measures")] == ["waiting"] * 3


def test_a_result_older_than_the_review_is_analyzed_again_from_the_step_that_read_the_older_one(runner):
    settings, entry, ran, _ = runner
    ws = process_recording(entry, settings)
    assert pipeline.older_than_review(ws) is None
    # Asked for the measures alone, or to compute them again: the measures would give the result the review as it is
    # now although the test was read for another hand, so the test is read again first.
    for asked, hand in (({"only": ("measures",)}, "left"), ({"force_from": "measures"}, "right"), ({}, "left")):
        ws.save_review({"hand": hand, "note": "steadied the board"})
        assert pipeline.older_than_review(ws) == "task"
        del ran[:]
        process_recording(entry, settings, **asked)
        assert ran == ["task", "measures"], asked
        assert ws.status()["task"]["message"] == f"Run again {HAND_CHANGED}. task ok"
        assert ws.status()["measures"]["message"] == "measures ok"
        assert pipeline.older_than_review(ws) is None
    # Asked to read the test again, as the server asks when a correction is saved, after it has marked the step as
    # waiting: the review is still the reason.
    ws.save_review({"hand": "right"})
    ws.invalidate_from("task")
    del ran[:]
    process_recording(entry, settings, force_from="task", only=("task", "measures"))
    assert ran == ["task", "measures"] and ws.status()["task"]["message"] == f"Run again {HAND_CHANGED}. task ok"
    # Once the test has been read with the current review, reading it again reports no reason.
    del ran[:]
    process_recording(entry, settings, force_from="task")
    assert ran == ["task", "measures"] and ws.status()["task"]["message"] == "task ok"
    # A note is not read by the analysis.
    ws.save_review({**ws.review(), "note": "tired"})
    assert pipeline.older_than_review(ws) is None
    # Only the measures read an older review: they alone are computed again, even when only the test is asked for.
    ws.save_review({**ws.review(), "trial_start_s": 2.0})
    write_json(ws.path("task.json"), {"review_read": pipeline.review_read(ws.review(), "task")})
    assert pipeline.older_than_review(ws) == "measures"
    del ran[:]
    process_recording(entry, settings, only=("task",))
    assert ran == ["measures"]
    assert ws.status()["measures"]["message"] == ("Run again because the start of the trial entered for this recording changed after it "
                                                  "last ran. measures ok")


def test_a_run_that_redoes_an_earlier_step_leaves_a_test_read_with_an_older_review_waiting(runner):
    settings, entry, ran, _ = runner
    ws = process_recording(entry, settings)
    ws.save_review({"penalties": {"supination": 0, "board_touch": 1, "drop": 0}})
    del ran[:]
    # Limited to the hands, the run must not go on to read the test on the hands it has not brought up to date.
    process_recording(entry, settings, force_from="hands", only=("hands",))
    assert ran == ["hands"]
    assert [ws.step_state(step) for step in STEPS[STEPS.index("calibration"):]] == ["waiting"] * 4
    # Brought up to date, everything after the hands runs, and the test is read with the review as it is now.
    del ran[:]
    process_recording(entry, settings)
    assert ran == list(STEPS[STEPS.index("calibration"):]) and pipeline.older_than_review(ws) is None
    assert not ws.status()["task"]["message"].startswith("Run again")


def test_the_command_line_reads_the_test_again_whatever_it_is_asked_and_says_so(runner, capsys):
    settings, entry, ran, _ = runner
    assert main(["process"]) == 0
    ws = workspace_of(settings, entry)
    why = "because the end of the trial entered for this recording changed after it last ran"
    for end, asked in ((20.0, ["--only", "measures"]), (21.0, ["--redo", "measures"]), (22.0, ["--only", "video"])):
        ws.save_review({"trial_end_s": end})
        del ran[:]
        capsys.readouterr()
        assert main(["process", *asked]) == 0
        assert ran == ["task", "measures"], asked
        out = capsys.readouterr().out
        # Said once before the run, naming what changed, and again in the step's message.
        assert out.index(f"\n   task runs again {why}.\n") < out.index("task:"), asked
        assert f"   {'task':12} {'done':8} Run again {why}. task ok\n" in out, asked
        # Each step that ran ends its progress line at 100%, whatever it last reported.
        assert "\r   task: 100%\n" in out and "\r   measures: 100%\n" in out, asked
    # Two entries changed: both are named.
    ws.save_review({"trial_end_s": 23.0, "hand": "left"})
    capsys.readouterr()
    assert main(["process", "--only", "measures"]) == 0
    assert "   task runs again because the hand and the end of the trial entered for this recording changed after it last ran.\n" \
        in capsys.readouterr().out
    # Three: listed with commas, the last after "and".
    ws.save_review({"task": "BBT", "trial_end_s": 24.0, "hand": "right"})
    assert main(["process", "--only", "measures"]) == 0
    assert ("   task runs again because the test, the hand and the end of the trial entered for this recording changed after it "
            "last ran.\n") in capsys.readouterr().out
    # A correction saved in the app has marked the test as waiting to be read again: the reason is still announced.
    ws.save_review({"task": "BBT", "trial_end_s": 25.0, "hand": "right"})
    ws.invalidate_from("task")
    capsys.readouterr()
    assert main(["process"]) == 0
    assert f"\n   task runs again {why}.\n" in capsys.readouterr().out
    # Up to date, it does nothing, and says so without an empty line.
    del ran[:]
    assert main(["process", "--only", "measures"]) == 0 and ran == []
    lines = capsys.readouterr().out.split("\n")
    assert lines[0] == f"{entry.patient} / {entry.id}" and "" not in lines[:-1] and lines[-1] == ""


def test_a_step_run_again_because_an_earlier_version_ran_it_says_that_and_not_that_the_review_changed(runner, capsys):
    settings, entry, ran, _ = runner
    assert main(["process"]) == 0
    ws = workspace_of(settings, entry)
    earlier = "because it was last run by an earlier version of the software"
    # Written by a version of the software that did not keep the review it read.
    write_json(ws.path("task.json"), {"task": "9HPT"})
    del ran[:]
    capsys.readouterr()
    assert main(["process", "--only", "measures"]) == 0
    out = capsys.readouterr().out
    assert ran == ["task", "measures"] and f"   task runs again {earlier}.\n" in out
    assert ws.status()["task"]["message"] == f"Run again {earlier}. task ok"
    # Out of date and read with another hand as well: the earlier version is the reason.
    ws.save_review({"hand": "right"})
    status = ws.status()
    status["task"]["version"] = STEP_VERSION["task"] - 1
    write_json(ws.status_path, status)
    del ran[:]
    capsys.readouterr()
    assert main(["process", "--only", "measures"]) == 0
    assert ran == ["task", "measures"] and f"   task runs again {earlier}.\n" in capsys.readouterr().out
    # The same applies when the step itself is asked for: the reason comes from the step as it was before it was forgotten.
    ws.save_review({"hand": "left"})
    status = ws.status()
    status["task"]["version"] = STEP_VERSION["task"] - 1
    write_json(ws.status_path, status)
    capsys.readouterr()
    assert main(["process", "--redo", "task"]) == 0
    assert f"   task runs again {earlier}.\n" in capsys.readouterr().out
    # A step asked for is announced too where the review changed, and not where it did not.
    ws.save_review({"hand": "right"})
    capsys.readouterr()
    assert main(["process", "--redo", "task"]) == 0
    assert f"   task runs again {HAND_CHANGED}.\n" in capsys.readouterr().out
    assert ws.status()["task"]["message"] == f"Run again {HAND_CHANGED}. task ok"
    assert main(["process", "--redo", "task"]) == 0
    assert "runs again" not in capsys.readouterr().out and ws.status()["task"]["message"] == "task ok"


def test_a_camera_none_of_whose_color_images_can_be_read_is_left_out_and_the_other_carries_the_analysis(tmp_path, monkeypatch):
    data = tmp_path / "data"
    hand = Hand("right", sway(WORK_CENTER, REACH, 3.0), **OPEN)
    truth = write_recording(data / "P1" / "9HPT" / "recording_0", (hand,), frames=90, quirks=NO_QUIRKS)
    for path in (truth.folder / SIDE).glob("color_*.jpg"):
        content = path.read_bytes()
        path.write_bytes(content[: len(content) // 3])
    settings = use_data_folder(data)
    (entry,) = scan_data_folders(settings.data_roots())[0].recordings
    given = {}

    def hands(recording, ws, settings, progress):
        # The hand detectors, which cannot run here, replaced by what they would see from the cameras passed in.
        given["hands"] = list(recording.cameras)
        for serial in recording.cameras:
            detect(truth, serial, pixel_noise=1.0).save(ws.hands(serial))
        return "hands found"

    monkeypatch.setitem(pipeline.STEP_FUNCTIONS, "hands", hands)
    ws = process_recording(entry, settings)
    assert all(ws.step_state(step) == "done" for step in STEPS)
    side_frames = open_recording(entry.folder).cameras[SIDE].n_color
    why = f"none of its {side_frames} color images could be read"
    assert ws.status()["video"]["message"] == f"1 preview video; camera {SIDE} left out: {why}"
    assert ws.video(FRONT).is_file() and not ws.video(SIDE).exists()
    assert given["hands"] == [FRONT]
    assert ws.status()["calibration"]["message"] == "one camera: positions come from its depth sensor only"
    assert list(RigCalibration.load(ws.path("calibration.json")).world_from_camera) == [FRONT]
    assert ws.status()["skeleton"]["message"].endswith("(0% seen by two cameras)")
    result = read_json(ws.path("result.json"))
    assert [camera["serial"] for camera in result["cameras"]] == [FRONT]
    assert result["recording"]["left_out"] == [{"serial": SIDE, "why": why}]
    (cameras,) = [item for item in result["quality"]["items"] if item["key"] == "cameras"]
    assert cameras["text"] == (f"Camera {SIDE} was left out of the analysis: {why}. Only camera {FRONT} is used, so hand positions come "
                               "from its depth sensor alone and are less exact.")
    # Once both cameras are past reading, there is nothing to analyze.
    for path in (truth.folder / FRONT).glob("color_*.jpg"):
        path.write_bytes(b"")
    with pytest.raises(StepFailed, match="None of the color images of this recording could be read"):
        process_recording(entry, settings, force_from="video")
    assert ws.step_state("video") == "failed"


def test_a_failing_step_is_recorded_and_the_rest_left_waiting(runner):
    settings, entry, ran, steps = runner
    steps["skeleton"].fail = True
    with pytest.raises(StepFailed, match="skeleton: The analysis stopped on an error"):
        process_recording(entry, settings)
    ws = workspace_of(settings, entry)
    failed = ws.status()["skeleton"]
    assert ws.step_state("skeleton") == "failed" and failed["message"] == pipeline.UNEXPECTED and failed["technical"] == "ValueError: no hand"
    assert ws.step_state("task") == "waiting"
    assert ran == ["video", "hands", "calibration", "skeleton"]


@pytest.mark.parametrize("error, sentence", [
    (EOFError(), pipeline.NO_WORKERS),
    (pipeline.BrokenProcessPool("A process in the process pool was terminated abruptly while the future was running or pending."), pipeline.NO_WORKERS),
    (OSError(28, "No space left on device"), pipeline.DISK_FULL),
    (PermissionError(13, "Permission denied", "/data/P1/rec/cam/color_000001.jpg"), pipeline.NOT_READABLE),
    (FileNotFoundError(2, "No such file or directory", "/models/hand_landmarker.task"), pipeline.MODELS_UNUSABLE),
    (MemoryError(), pipeline.OUT_OF_MEMORY),
    (ZeroDivisionError("float division by zero"), pipeline.UNEXPECTED),
])
def test_a_step_that_stops_on_an_error_says_why_in_a_sentence_and_keeps_the_errors_name_beside_it(runner, error, sentence):
    settings, entry, _, steps = runner

    def stop(*args):
        raise error

    steps["hands"] = stop
    with pytest.raises(StepFailed) as told:
        process_recording(entry, settings)
    failed = workspace_of(settings, entry).status()["hands"]
    name = type(error).__name__
    # The sentence is all the app shows as the reason; the name of the error is only in the technical detail.
    assert failed["state"] == "failed" and failed["message"] == sentence and name not in failed["message"] and name not in str(told.value)
    assert failed["technical"].startswith(name) and name in failed["detail"]
    assert str(told.value) == f"hands: {sentence}"


def test_a_command_line_batch_analyzes_again_what_a_later_recording_sent_back_to_calibration(runner, monkeypatch, capsys):
    settings, entry, ran, _ = runner
    write_recording(entry.folder.parent / "recording_1", frames=6, scale=0.25, quirks=NO_QUIRKS, epoch_ms=synthetic.EPOCH_MS + MINUTE_MS)
    first, second = scan_data_folders(settings.data_roots())[0].recordings

    def reopen(done, settings):
        # The second recording lends the first a camera relation it did not have when it was calibrated.
        if done != second:
            return []
        workspace_of(settings, first).invalidate_from("calibration")
        return [first]

    monkeypatch.setattr(pipeline, "reopen_borrowers", reopen)
    assert main(["process"]) == 0
    assert ran == [*STEPS, *STEPS, *STEPS[STEPS.index("calibration"):]]
    assert all(workspace_of(settings, first).step_state(step) == "done" for step in STEPS)
    # A batch limited to the second recording leaves the first for a later run, and says so.
    del ran[:]
    assert main(["process", "--recording", second.id, "--redo", "calibration"]) == 0
    assert ran == list(STEPS[STEPS.index("calibration"):])
    assert workspace_of(settings, first).step_state("calibration") == "waiting"
    assert f"{first.id} was sent back to calibration" in capsys.readouterr().out


def test_the_command_line_shows_the_progress_of_each_step_on_a_line_of_its_own(runner, capsys):
    assert main(["process"]) == 0
    lines = [line.rsplit("\r", 1)[-1] for line in capsys.readouterr().out.split("\n")]
    assert [line.split(":")[0].strip() for line in lines if line.endswith("%")] == list(STEPS)


def test_a_recording_that_cannot_be_read_fails_its_first_step_and_the_batch_goes_on(runner):
    settings, entry, ran, _ = runner
    # A recording made a minute earlier, whose camera file was damaged in copying.
    broken = write_recording(entry.folder.parent / "broken", frames=6, scale=0.25, quirks=NO_QUIRKS,
                             epoch_ms=synthetic.EPOCH_MS - MINUTE_MS)
    (broken.folder / FRONT / "calibration.json").write_text("{")
    assert main(["process"]) == 1
    first, second = scan_data_folders(settings.data_roots())[0].recordings
    assert first.name == "broken" and second == entry
    ws = workspace_of(settings, first)
    assert ws.step_state("video") == "failed"
    message = ws.status()["video"]["message"]
    assert message.startswith("The recording could not be read:") and "calibration.json" in message
    assert [ws.step_state(step) for step in STEPS[1:]] == ["waiting"] * (len(STEPS) - 1)
    assert ran == list(STEPS)
    assert all(workspace_of(settings, entry).step_state(step) == "done" for step in STEPS)
