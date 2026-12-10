"""Which test a recording shows, what the task step writes, which images of each camera an instant may use, and
which part of the table is mapped."""

import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest

from synthetic import FRONT, LAYOUTS, SIDE, Quirks, write_recording
from ue_assess import pipeline, tasks
from ue_assess.config import Settings, load_settings
from ue_assess.io.data_folders import RecordingEntry
from ue_assess.io.recording import open_recording
from ue_assess.model import ESTIMATED, MEASURED, UNRELIABLE, TaskResult, Trial, Value
from ue_assess.pose.fuse import SIZE_SAMPLES
from ue_assess.tasks import fdt, nhpt
from ue_assess.tasks.scene import DEPTH_RANGE_M, LOOKED_AT_HALF_M, Region, TableScene
from ue_assess.workspace import Workspace, read_json

PERIOD_S = 1.0 / 60.0


def detectors(monkeypatch, scores, analysis=None):
    """Stand-in test modules: each finds its apparatus with the given score, or nothing where none is given.

    They keep the real module's rules (its penalties), which are not what is stood in for.
    """
    real = tasks.import_module

    def module(path):
        task = next(t for t, m in tasks.MODULES.items() if m == path)
        found = None if task not in scores else {"score": scores[task], "test": task}
        return SimpleNamespace(locate=lambda scene, skeleton: found, analyze=lambda *args: analysis,
                               PENALTY_S=getattr(real(path), "PENALTY_S", {}))
    monkeypatch.setattr(tasks, "import_module", module)


# ---------------------------------------------------------------------------
# Which test it is: the clinician, then a sure detection, then the folder name
# ---------------------------------------------------------------------------


def test_the_clinicians_choice_outranks_the_video_and_the_folder(monkeypatch):
    detectors(monkeypatch, {"9HPT": 0.9, "BBT": 0.3, "FDT": 0.2})
    task, apparatus, report = tasks.identify(None, None, hint="FDT", chosen="BBT")
    assert (task, apparatus["test"], report["source"]) == ("BBT", "BBT", "clinician")
    assert report["detected"] == "9HPT"
    # Chosen but not found on the table: the test is kept, without an apparatus to read it from.
    detectors(monkeypatch, {"9HPT": 0.9})
    assert tasks.identify(None, None, hint="FDT", chosen="BBT")[:2] == ("BBT", None)


def test_an_apparatus_recognized_surely_enough_outranks_the_folder_name(monkeypatch):
    detectors(monkeypatch, {"9HPT": tasks.SURE, "FDT": 0.5})
    task, apparatus, report = tasks.identify(None, None, hint="FDT", chosen=None)
    assert (task, apparatus["test"], report["source"], report["detected"]) == ("9HPT", "9HPT", "detected", "9HPT")


def test_the_folder_name_counts_only_where_its_apparatus_was_found(monkeypatch):
    detectors(monkeypatch, {"9HPT": 0.456, "FDT": 0.4})
    task, apparatus, report = tasks.identify(None, None, hint="FDT", chosen=None)
    assert (task, apparatus["test"]) == ("FDT", "FDT")
    assert report == {"clinician": None, "folder_hint": "FDT", "detected": None, "scores": {"9HPT": 0.46, "FDT": 0.4},
                      "source": "folder name"}
    assert tasks.identify(None, None, hint="BBT", chosen=None) == (None, None, {**report, "folder_hint": "BBT", "source": "none"})


# ---------------------------------------------------------------------------
# Who did the test
# ---------------------------------------------------------------------------


def hands_of_size(*sizes):
    """A skeleton with hands of the given sizes, as two cameras measured them; None for a size no camera measured."""
    return SimpleNamespace(hands=[SimpleNamespace(size_m=np.nan if size is None else size, size_samples=0 if size is None else SIZE_SAMPLES)
                                  for size in sizes])


ADULT, CHILD = 0.077, 0.043  # spans of an adult's hand and of a 4-year-old's (m)
WHO = "Two people's hands worked at the board; the larger was taken as the patient's."


def test_the_larger_of_two_people_s_hands_taken_as_the_patient_s_is_for_the_clinician_to_check():
    # The adult's hand was taken as the patient's while the child's also worked at the board: the result says so.
    assert tasks.who_did_the_test(hands_of_size(ADULT, CHILD), 0, [0, 1], "board") == WHO
    assert tasks.who_did_the_test(hands_of_size(ADULT, CHILD), 0, [1], "box") == WHO.replace("board", "box")
    # Nothing is said where the patient's hand so taken is the smaller, where the smaller did nothing at the apparatus,
    # where the two are of about one size, or where a size was not measured.
    for skeleton, working, at_work in ((hands_of_size(ADULT, CHILD), 1, [0, 1]), (hands_of_size(ADULT, CHILD), 0, [0]),
                                       (hands_of_size(ADULT, 0.9 * ADULT), 0, [0, 1]), (hands_of_size(ADULT, None), 0, [0, 1]),
                                       (hands_of_size(ADULT, CHILD), None, [0, 1])):
        assert tasks.who_did_the_test(skeleton, working, at_work, "board") is None


def test_a_value_that_rests_on_what_a_check_asks_gives_it_as_a_reason():
    # It becomes an estimate that says why; one already less sure keeps its status; one that is not there, or that says
    # it already, is left as it is; and with nothing to say, nothing changes.
    timed = Value(24.0, "s", MEASURED, [])
    assert tasks.bears_on(timed, WHO) == Value(24.0, "s", ESTIMATED, [WHO])
    assert tasks.bears_on(Value(24.0, "s", UNRELIABLE, ["Why."]), WHO) == Value(24.0, "s", UNRELIABLE, ["Why.", WHO])
    for value in (Value.missing("blocks", "No start."), Value(24.0, "s", ESTIMATED, [WHO])):
        assert tasks.bears_on(value, WHO) == value
    assert tasks.bears_on(timed, None) == timed
    # The check itself reads on its own, and repeats the reason up to its request.
    assert tasks.check(WHO, tasks.ASK_WHO) == f"{WHO} Please check who did the test."


def test_checks_are_written_with_the_notes_and_remarks():
    result = TaskResult(task="9HPT", apparatus={}, events=[], trial=Trial(None, None), outcome_label="Time to complete",
                        outcome=Value.missing("s", "Not found."), notes=["A note."], remarks=["A remark."], checks=["Please check it."])
    assert {key: result.to_dict()[key] for key in ("notes", "remarks", "checks")} == {"notes": ["A note."], "remarks": ["A remark."],
                                                                                       "checks": ["Please check it."]}


# ---------------------------------------------------------------------------
# What the task step writes for the app, the measures and the note
# ---------------------------------------------------------------------------


@pytest.fixture
def task_step(tmp_path, monkeypatch):
    """The task step with the calibration, skeleton and scene it reads replaced by stand-ins."""
    monkeypatch.setattr(pipeline.RigCalibration, "load", lambda path: "rig")
    monkeypatch.setattr(pipeline.Skeleton3D, "load", lambda path: "skeleton")
    monkeypatch.setattr(pipeline, "TableScene", lambda recording, rig: SimpleNamespace(cameras={}, unreadable_color={}, unreadable_depth={}))
    entry = RecordingEntry(id="rec-0a1b2c", patient="P1", folder=tmp_path / "rec", name="rec", cameras=(), started_at=None,
                           duration_s=None, task_hint="BBT", path_hint="BBT")
    ws = Workspace(tmp_path / "results")
    ws.folder.mkdir()

    def run():
        message = pipeline.step_task(SimpleNamespace(clock_shared=True), ws, load_settings(), lambda step, fraction: None, entry)
        return message, read_json(ws.path("task.json"))
    return ws, run


def test_the_task_step_writes_which_test_it_read_and_why(task_step, monkeypatch):
    ws, run = task_step
    result = TaskResult(task="9HPT", apparatus={"score": 0.9}, events=[], trial=Trial(start=1.0, end=20.0, status="completed"),
                        outcome_label="Time to complete", outcome=Value(19.0, "s"), counts={"pegs_placed": Value(9.0, "pegs")})
    detectors(monkeypatch, {"9HPT": 0.9}, analysis=result)
    message, written = run()
    assert message == "9HPT: time to complete 19 s (measured); test completed"
    assert written["task"] == "9HPT"
    # The app warns when the folder name and the video disagree; it reads the detected test from the selection.
    assert written["selection"] == {"clinician": None, "folder_hint": "BBT", "detected": "9HPT", "scores": {"9HPT": 0.9}, "source": "detected"}
    assert "detected" not in written
    assert written["count_labels"] == {"pegs_placed": "Pegs placed"}


def test_the_penalties_are_named_before_any_are_entered(task_step, monkeypatch):
    ws, run = task_step
    result = TaskResult(task="FDT", apparatus={"score": 0.9}, events=[], trial=Trial(start=1.0, end=20.0, status="completed"),
                        outcome_label="Time to complete", outcome=Value(19.0, "s"), counts={"pegs_turned": Value(16.0, "pegs")})
    detectors(monkeypatch, {"FDT": 0.9}, analysis=result)
    _, written = run()
    assert written["count_labels"] == {
        "pegs_turned": "Pegs turned", "penalty_supination": "Penalties for turning the palm up",
        "penalty_board_touch": "Penalties for touching the board", "penalty_drop": "Penalties for dropping a peg",
    }


def test_without_an_apparatus_the_task_step_says_why_there_is_no_score(task_step, monkeypatch):
    ws, run = task_step
    detectors(monkeypatch, {})
    message, written = run()
    assert message == "no test apparatus recognized"
    note, check = pipeline.no_apparatus(None)
    assert written == {"task": None, "selection": {"clinician": None, "folder_hint": "BBT", "detected": None, "scores": {}, "source": "none"},
                       "notes": [note], "checks": [check], "review_read": pipeline.review_read({}, "task")}
    ws.save_review({"task": "FDT"})
    _, written = run()
    assert (written["task"], written["selection"]["source"]) == (None, "clinician")
    assert (written["notes"], written["checks"]) == ([pipeline.no_apparatus("FDT")[0]], [pipeline.no_apparatus("FDT")[1]])


def damaged(truth, serial: str, frames: tuple[int, ...], kind: str = "depth"):
    """The recording with the given depth (or color) files of one camera cut short, as a copy gone wrong leaves them."""
    recording = open_recording(truth.folder)
    camera = recording.cameras[serial]
    path = camera.depth_path if kind == "depth" else camera.color_path
    for j in frames:
        path(j).write_bytes(path(j).read_bytes()[:200])
    return recording


def test_the_task_step_says_how_many_depth_images_of_each_camera_could_not_be_read(tmp_path, monkeypatch):
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25)
    damaged(truth, FRONT, (3,))
    recording = damaged(truth, SIDE, (5, 6, 7))
    rig = truth.rig()
    # A side camera whose clock the calibration found to run 0.25 s behind the front camera's.
    rig.time_offset_s[SIDE] = 0.25
    monkeypatch.setattr(pipeline.RigCalibration, "load", lambda path: rig)
    monkeypatch.setattr(pipeline.Skeleton3D, "load", lambda path: "skeleton")
    entry = RecordingEntry(id="rec-0a1b2c", patient="P1", folder=truth.folder, name="rec", cameras=(FRONT, SIDE), started_at=None,
                           duration_s=None, task_hint="BBT", path_hint="BBT")
    ws = Workspace(tmp_path / "results")
    ws.folder.mkdir()

    def identify(found):
        """A search for the apparatus that looks at every depth image of each camera and finds ``found``."""
        def look(scene, skeleton, hint, chosen):
            for serial, camera in scene.cameras.items():
                for t in camera.depth_time + rig.time_offset_s[serial]:
                    scene.depth(serial, float(t))
            return found, {"score": 0.9} if found else None, {"source": "detected" if found else "none"}
        return look

    # When each depth image of the side camera was taken, on the common timeline.
    at = recording.cameras[SIDE].depth_time + rig.time_offset_s[SIDE]

    def read(end):
        """The task step's notes and remarks for a timed part from the side camera's 7th depth image to ``end``."""
        result = TaskResult(task="BBT", apparatus={"score": 0.9}, events=[], trial=Trial(start=float(at[6]), end=end, status="completed"),
                            outcome_label="Blocks in 60 s", outcome=Value(40.0, "blocks"), notes=["A note of the detector."])
        monkeypatch.setattr(tasks, "analyze", lambda *args: result)
        pipeline.step_task(open_recording(truth.folder), ws, settings, lambda step, fraction: None, entry)
        written = read_json(ws.path("task.json"))
        return written["notes"], written.get("remarks")

    # The cameras are named by their serial numbers, as the quality panel names them; the app shows a name given in
    # Settings in their place (results.name_cameras).
    settings = Settings()
    monkeypatch.setattr(tasks, "identify", identify("BBT"))
    # Only the images taken in the timed part, at its first and last instants too, can change the score; the others are
    # not reported.
    needed = "Of the depth images needed to read the test,"
    assert read(float(at[7])) == (
        ["A note of the detector.",
         f"{needed} 2 taken by camera {SIDE} during the timed part could not be read and were treated as showing nothing."], [])
    # While the timed part is not known, any of them can.
    said = [f"{needed} 1 taken by camera {FRONT} could not be read and was treated as showing nothing.",
            f"{needed} 3 taken by camera {SIDE} could not be read and were treated as showing nothing."]
    assert read(None) == (["A note of the detector.", *said], [])
    monkeypatch.setattr(tasks, "identify", identify(None))
    pipeline.step_task(recording, ws, settings, lambda step, fraction: None, entry)
    assert read_json(ws.path("task.json"))["notes"] == [pipeline.no_apparatus(None)[0], *said]


def test_the_task_step_says_how_many_color_images_of_each_camera_could_not_be_read(tmp_path, monkeypatch):
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25)
    damaged(truth, FRONT, (2,), "color")
    recording = damaged(truth, SIDE, (5, 9), "color")
    rig = truth.rig()
    monkeypatch.setattr(pipeline.RigCalibration, "load", lambda path: rig)
    monkeypatch.setattr(pipeline.Skeleton3D, "load", lambda path: "skeleton")
    entry = RecordingEntry(id="rec-0a1b2c", patient="P1", folder=truth.folder, name="rec", cameras=(FRONT, SIDE), started_at=None,
                           duration_s=None, task_hint="BBT", path_hint="BBT")
    ws = Workspace(tmp_path / "results")
    ws.folder.mkdir()

    def look(scene, skeleton, hint, chosen):
        """A search for the apparatus that looks at every color image of each camera and finds the box."""
        for serial, camera in scene.cameras.items():
            for t in camera.color_time + rig.time_offset_s[serial]:
                scene.color(serial, float(t))
        return "BBT", {"score": 0.9}, {"source": "detected"}

    # The timed part begins with the side camera's 6th color image, one of those that cannot be read; its depth image was
    # taken earlier.
    start = float(recording.cameras[SIDE].color_time[5] + rig.time_offset_s[SIDE])
    result = TaskResult(task="BBT", apparatus={"score": 0.9}, events=[], trial=Trial(start=start, end=start + 60.0, status="completed"),
                        outcome_label="Blocks in 60 s", outcome=Value(40.0, "blocks"))
    monkeypatch.setattr(tasks, "identify", look)
    monkeypatch.setattr(tasks, "analyze", lambda *args: result)
    pipeline.step_task(recording, ws, Settings(), lambda step, fraction: None, entry)
    written = read_json(ws.path("task.json"))
    assert written["notes"] == [f"Of the color images needed to read the test, 2 taken by camera {SIDE} during the timed part could not be read "
                                "and were left out."]
    # The one outside it is counted with all others under its camera, from the preview video (results.quality_panel).
    assert written["remarks"] == []


# ---------------------------------------------------------------------------
# The images an instant may use
# ---------------------------------------------------------------------------


def test_the_scene_shows_each_camera_as_it_was_at_the_time_asked_for(tmp_path):
    truth = write_recording(tmp_path / "recording_20261124_123457", frames=30, scale=0.25, quirks=Quirks(timestamp_lag_s={SIDE: 0.1}))
    recording = open_recording(truth.folder)
    scene = TableScene(recording, truth.rig())
    camera = recording.cameras[SIDE]
    # A time on the timeline all cameras share (the front camera's) at which the side camera took its picture k.
    common = truth.scene_time(SIDE, camera.color_time) - truth.cameras[FRONT].scene_minus_recording_s
    assert [scene.color_index(SIDE, float(t)) for t in common] == list(range(camera.n_color))
    for t in truth.scene_time(SIDE, camera.depth_time) - truth.cameras[FRONT].scene_minus_recording_s:
        own = float(t) - truth.time_offset_s(SIDE)
        assert np.array_equal(scene.depth(SIDE, float(t)), camera.read_depth(camera.depth_index_at(own)[0]))


def test_a_depth_image_counts_for_an_instant_only_if_taken_close_enough_to_it(tmp_path):
    # The side camera lost its tenth depth frame, and its time stamps read 30 ms late.
    quirks = Quirks(repeated_rows=0.0, depth_lead_frames=0.0, start_s={}, dropped=((SIDE, "depth", 10),), timestamp_lag_s={SIDE: 0.03})
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25, quirks=quirks)
    recording = open_recording(truth.folder)
    rig = truth.rig()
    scene = TableScene(recording, rig)
    side = recording.cameras[SIDE]
    # Times on the common timeline, where the side camera's own times are moved by its clock offset.
    taken = side.depth_time + rig.time_offset_s[SIDE]
    assert [scene.depth_index_near(SIDE, t, 0.001) for t in taken] == list(range(side.n_depth))
    assert scene.depth_index_near(SIDE, taken[5] + 0.4 * PERIOD_S, 0.5 * PERIOD_S) == 5
    # Where the lost frame was taken, the nearest image is a whole frame period away.
    lost = taken[9] + PERIOD_S
    assert scene.depth_index_near(SIDE, lost, 0.5 * PERIOD_S) is None
    assert scene.depth_index_near(SIDE, lost, 1.1 * PERIOD_S) in (9, 10)


def test_a_depth_image_that_cannot_be_read_shows_nothing(tmp_path):
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25)
    recording = damaged(truth, SIDE, (7,))
    rig = truth.rig()
    scene = TableScene(recording, rig)
    side = recording.cameras[SIDE]
    at = side.depth_time + rig.time_offset_s[SIDE]  # when each depth image was taken, on the common timeline
    image = scene.depth(SIDE, float(at[7]))
    assert image.shape == (side.calibration.depth.height, side.calibration.depth.width) and image.dtype == np.uint16 and not image.any()
    # No reading means no surface: the camera adds nothing to a height map of that instant.
    region = scene.working_region()
    assert len(scene.cloud(SIDE, float(at[7]))) == 0 and np.isnan(scene.height_map(float(at[7]), region, serials=[SIDE])).all()
    assert np.isfinite(scene.height_map(float(at[6]), region, serials=[SIDE])).any()
    assert np.array_equal(scene.depth(SIDE, float(at[6])), side.read_depth(6))
    assert scene.unreadable_depth == {FRONT: set(), SIDE: {7}}


def test_the_nine_hole_peg_reader_reads_a_depth_image_that_cannot_be_read_as_showing_nothing(tmp_path):
    # The side camera lost its depth frames 10 to 16 in recording, and the file of the fifth it kept is damaged.
    quirks = Quirks(repeated_rows=0.0, depth_lead_frames=0.0, start_s={}, dropped=tuple((SIDE, "depth", n) for n in range(10, 17)))
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25, quirks=quirks)
    recording = damaged(truth, SIDE, (5,))
    rig = truth.rig()
    scene = TableScene(recording, rig)
    region = scene.working_region()
    middle = np.array([(region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2])
    # Of a board, the reader of its holes' depth needs the hole spacing, the height of the top and where this camera sees
    # the middle of the holes.
    board = SimpleNamespace(pitch=0.044, top=0.02, views={SIDE: SimpleNamespace(center=middle, level=0.02)})
    at = recording.cameras[SIDE].depth_time + rig.time_offset_s[SIDE]
    assert len(nhpt._depth_view(scene, board, SIDE, float(at[4]), middle).height) > 0
    assert len(nhpt._depth_view(scene, board, SIDE, float(at[5]), middle).height) == 0
    assert scene.unreadable_depth == {FRONT: set(), SIDE: {5}}
    # In the middle of the lost frames the nearest depth image is four frame periods away: the camera did not see that instant.
    assert nhpt._depth_view(scene, board, SIDE, float(at[9]) + 4 * PERIOD_S, middle) is None


def test_a_color_image_that_cannot_be_read_is_no_picture(tmp_path):
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25)
    recording = damaged(truth, SIDE, (7,), "color")
    rig = truth.rig()
    scene = TableScene(recording, rig)
    side = recording.cameras[SIDE]
    at = side.color_time + rig.time_offset_s[SIDE]  # when each color image was taken, on the common timeline
    assert scene.color(SIDE, float(at[7])) is None and scene.color_frame(SIDE, 7) is None
    assert np.array_equal(scene.color(SIDE, float(at[6])), side.read_color(6))
    assert scene.unreadable_color == {FRONT: set(), SIDE: {7}} and scene.unreadable_depth == {FRONT: set(), SIDE: set()}


def test_the_nine_hole_peg_reader_takes_a_color_image_that_cannot_be_read_for_a_frame_not_taken(tmp_path):
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25)
    recording = damaged(truth, SIDE, (5,), "color")
    rig = truth.rig()
    scene = TableScene(recording, rig)
    region = scene.working_region()
    middle = np.array([(region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2])
    at = recording.cameras[SIDE].color_time + rig.time_offset_s[SIDE]
    assert nhpt._gray_frame(scene, SIDE, float(at[4])).ndim == 2 and nhpt._gray_frame(scene, SIDE, float(at[5])) is None
    # Looking for the board, the camera shows no grid at that instant.
    around = Region(middle[0] - 0.1, middle[1] - 0.1, middle[0] + 0.1, middle[1] + 0.1)
    assert nhpt._grid_in_view(scene, SIDE, float(at[5]), around, 0.02) is None
    # Reading the board, the camera says nothing at that instant, as for a frame it did not take; the other camera reads on.
    holes = np.array([[0.044 * (i - 1), 0.044 * (j - 1)] for i in range(3) for j in range(3)])
    views = {serial: nhpt.View(middle, holes, np.ones(9), 0.02) for serial in (FRONT, SIDE)}
    board = nhpt.Board(0.02, 0.044, 0.005, middle, holes, views, 0.0)
    assert set(nhpt.observe(scene, board, float(at[4]), None, np.zeros((0, 3))).disc) == {FRONT, SIDE}
    assert set(nhpt.observe(scene, board, float(at[5]), None, np.zeros((0, 3))).disc) == {FRONT}
    assert scene.unreadable_color == {FRONT: set(), SIDE: {5}}


def test_the_functional_dexterity_reader_reads_nothing_off_a_color_image_that_cannot_be_read(tmp_path):
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25)
    recording = damaged(truth, SIDE, (5,), "color")
    rig = truth.rig()
    scene = TableScene(recording, rig)
    region = scene.working_region()
    middle = np.array([(region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2])
    at = recording.cameras[SIDE].color_time + rig.time_offset_s[SIDE]
    # The pegs' tops are looked for in the clearest pictures that can be read, here those taken at 5, 4 and 3.
    pictures = fdt.first_pictures(scene, at[[5, 4, 3]], 2)
    assert [len(found) for found in pictures.values()] == [2, 2]
    assert np.array_equal(pictures[SIDE][0], recording.cameras[SIDE].read_color(4))
    # The pegs are not read at that instant, neither their color nor their depth.
    tops = np.array([[*middle, 0.03], [middle[0] + 0.03, middle[1], 0.03]])
    looks = fdt._look(scene, SIDE, tops, 0.02, 0.006, at[3:7])
    assert np.isnan(looks.color[2]).all() and np.isnan(looks.top[2]).all() and np.isfinite(looks.color[[0, 1, 3]]).all()
    # Without any picture of an instant, the board is where it was looked for, in doubt.
    damaged(truth, FRONT, (scene.color_index(FRONT, float(at[5])),), "color")
    near = np.array([0.01, 0.0, 0.0])
    place, doubt = fdt._board_place(scene, {}, near, float(at[5]))
    assert np.array_equal(place, near) and doubt


def test_the_functional_dexterity_reader_leaves_out_a_camera_none_of_whose_color_images_can_be_read(tmp_path, monkeypatch):
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25)
    every = {serial: tuple(range(camera.n_color)) for serial, camera in open_recording(truth.folder).cameras.items()}
    recording = damaged(truth, SIDE, every[SIDE], "color")
    rig = truth.rig()
    scene = TableScene(recording, rig)
    region = scene.working_region()
    middle = np.array([(region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2])
    at = recording.cameras[FRONT].color_time + rig.time_offset_s.get(FRONT, 0.0)
    # The pegs' tops are looked for in the front camera's pictures alone.
    assert list(fdt.first_pictures(scene, at[[5, 4, 3]], 2)) == [FRONT]
    # So is the board, when it is followed.
    flattened = []
    flatten = scene.flatten
    monkeypatch.setattr(scene, "flatten", lambda serial, *args: flattened.append(serial) or flatten(serial, *args))
    sites = [[middle[0] + dx, middle[1] + dy, 0.03] for dy in (-0.015, 0.015) for dx in (-0.015, 0.015)]
    apparatus = {"sites": sites, "rows": 2, "columns": 2, "pitch_m": 0.03, "peg_top_m": 0.03, "peg_top_radius_m": 0.006,
                 "block_top_m": 0.02, "view_offsets_m": {}}
    place, _ = fdt._board_place(scene, apparatus, np.zeros(3), float(at[5]))
    assert set(flattened) == {FRONT} and place.shape == (3,)
    # Where no camera has a picture that can be read, the pegs' tops cannot be found, and with them the board.
    damaged(truth, FRONT, every[FRONT], "color")
    grid = fdt.Grid(middle - 0.015, np.array([0.03, 0.0]), np.ones((2, 2), bool), 0.03, 0.02)
    monkeypatch.setattr(fdt, "_search_region", lambda scene, skeleton: region)
    monkeypatch.setattr(fdt, "grid_in", lambda maps, region: (grid, maps[0], np.ones(len(maps), bool)))
    assert fdt.locate(scene, None) is None


# ---------------------------------------------------------------------------
# The part of the table that is mapped
# ---------------------------------------------------------------------------


def test_a_camera_whose_optical_axis_meets_the_table_out_of_depth_range_says_nothing_of_where_to_map(tmp_path):
    # SIDE tilted down by 10 degrees: its optical axis meets the table 2.6 m away, beyond what its depth is used for.
    shallow = {FRONT: LAYOUTS["demo"][FRONT], SIDE: dataclasses.replace(LAYOUTS["demo"][SIDE], tilt_deg=10.0)}
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25, layout=shallow)
    rig = truth.rig()
    scene = TableScene(open_recording(truth.folder), rig)
    front = rig.world_from_camera[FRONT]
    axis = front.rotate(np.array([0.0, 0.0, 1.0]))
    center = (front.t - front.t[2] / axis[2] * axis)[:2]
    region = scene.working_region()
    assert (region.x0, region.y0, region.x1, region.y1) == pytest.approx((*(center - LOOKED_AT_HALF_M), *(center + LOOKED_AT_HALF_M)))


def test_without_an_optical_axis_meeting_the_table_in_range_the_table_the_cameras_see_is_mapped(tmp_path):
    shallow = {serial: dataclasses.replace(design, tilt_deg=10.0) for serial, design in LAYOUTS["demo"].items()}
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25, layout=shallow)
    scene = TableScene(open_recording(truth.folder), truth.rig())
    region = scene.working_region()
    middle = np.array([(region.x0 + region.x1) / 2, (region.y0 + region.y1) / 2, 0.0])
    # The middle of the region is on the table where a camera sees it, within the range its depth is used for, not
    # below the reference camera, where neither camera sees anything.
    seen = []
    for camera in truth.cameras.values():
        u, v = camera.color.project(middle)
        seen.append(0 <= u < camera.color.width and 0 <= v < camera.color.height and camera.color.from_world(middle)[2] < DEPTH_RANGE_M)
    assert any(seen)


def test_the_table_is_mapped_around_the_hands_or_else_around_where_the_cameras_look(tmp_path):
    truth = write_recording(tmp_path / "rec", frames=30, scale=0.25)
    rig = truth.rig()
    scene = TableScene(open_recording(truth.folder), rig)
    hits = []
    for serial in scene.serials:
        pose = rig.world_from_camera[serial]
        axis = pose.rotate(np.array([0.0, 0.0, 1.0]))
        hits.append((pose.t - pose.t[2] / axis[2] * axis)[:2])
    center = np.mean(hits, axis=0)
    for no_hand in (None, np.full((5, 2), np.nan)):
        region = scene.working_region(no_hand)
        assert (region.x0, region.y0, region.x1, region.y1) == pytest.approx((*(center - LOOKED_AT_HALF_M), *(center + LOOKED_AT_HALF_M)))
    # It holds an apparatus that reaches 0.51 m from that spot each way, as one did where a camera looked farther out.
    assert region.x0 < center[0] - 0.51 and region.x1 > center[0] + 0.51 and region.y0 < center[1] - 0.51 and region.y1 > center[1] + 0.51
    hand =np.array([[0.40, 0.00], [0.50, 0.10]])
    region = scene.working_region(hand)
    assert (region.x0, region.y0, region.x1, region.y1) == pytest.approx((0.401 - 0.25, 0.001 - 0.25, 0.499 + 0.25, 0.099 + 0.25))
