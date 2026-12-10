"""Result folders: where they are, what state each step is in, and how files are written."""

import json
import os
from pathlib import Path

import pytest

from ue_assess import workspace
from ue_assess.workspace import STEP_VERSION, STEPS, Workspace, read_json, safe_name, write_json


@pytest.fixture
def ws(tmp_path):
    return Workspace.for_recording(tmp_path / "library", "P1", "recording_20261124_123457-213bd7")


def test_a_recording_gets_its_own_folder_under_its_patient(tmp_path, ws):
    assert ws.folder == tmp_path / "library" / "P1" / "recording_20261124_123457-213bd7"
    assert ws.path("task.json") == ws.folder / "task.json"
    assert ws.hands("900000000002") == ws.folder / "hands_900000000002.npz"
    assert ws.video("900000000002") == ws.folder / "video_900000000002.mp4"
    assert ws.status_path == ws.folder / "status.json"
    # Looking at a result folder does not create it.
    assert not ws.folder.exists()


@pytest.mark.parametrize("name, safe", [
    ("P12", "P12"),
    ("Smith, Anna (2015)", "Smith, Anna (2015)"),
    ('a/b\\c:d*e?f"g<h>i|j', "a_b_c_d_e_f_g_h_i_j"),
    ("tab\there", "tab_here"),
    ("ends with dots... ", "ends with dots"),
    ("..", "_"),
    ("", "_"),
])
def test_names_are_made_safe_for_any_drive(name, safe):
    assert safe_name(name) == safe


def test_a_patient_name_cannot_lead_out_of_the_library(tmp_path):
    escaped = Workspace.for_recording(tmp_path / "library", "../../elsewhere", "../x")
    assert escaped.folder.parent.parent == tmp_path / "library"
    assert (tmp_path / "library") in escaped.folder.resolve().parents


def test_a_step_goes_from_waiting_through_running_to_done(ws):
    assert ws.status() == {}
    assert [ws.step_state(step) for step in STEPS] == ["waiting"] * len(STEPS)

    ws.mark("hands", "running", progress=0.123456)
    assert ws.step_state("hands") == "running"
    assert ws.status()["hands"]["progress"] == 0.123

    ws.mark("hands", "done", "hand seen in 96% of frames")
    assert ws.step_state("hands") == "done"
    entry = ws.status()["hands"]
    assert entry["message"] == "hand seen in 96% of frames"
    assert entry["version"] == STEP_VERSION["hands"]
    assert "progress" not in entry
    # The other steps are untouched.
    assert ws.step_state("video") == "waiting" and ws.step_state("calibration") == "waiting"


def test_a_failed_step_keeps_its_message_and_details(ws):
    ws.mark("calibration", "failed", "ValueError: too few depth points", detail="Traceback ...")
    assert ws.step_state("calibration") == "failed"
    assert ws.status()["calibration"]["message"] == "ValueError: too few depth points"
    assert ws.status()["calibration"]["detail"] == "Traceback ..."


def test_a_step_done_by_older_code_is_outdated(ws, monkeypatch):
    for step in STEPS:
        ws.mark(step, "done")
    ws.mark("task", "failed", "no apparatus")
    monkeypatch.setitem(workspace.STEP_VERSION, "hands", STEP_VERSION["hands"] + 1)
    monkeypatch.setitem(workspace.STEP_VERSION, "task", STEP_VERSION["task"] + 1)
    assert ws.step_state("hands") == "outdated"
    # Each step answers for itself; it is the pipeline that re-runs what follows.
    assert ws.step_state("video") == "done" and ws.step_state("calibration") == "done"
    # Only finished work can be out of date. A failure stays a failure.
    assert ws.step_state("task") == "failed"
    ws.mark("hands", "done")
    assert ws.step_state("hands") == "done"


def test_invalidating_a_step_forgets_it_and_all_later_ones(ws):
    for step in STEPS:
        ws.mark(step, "done")
    ws.invalidate_from("calibration")
    assert [ws.step_state(step) for step in STEPS] == ["done", "done", "waiting", "waiting", "waiting", "waiting"]
    ws.invalidate_from(STEPS[0])
    assert ws.status() == {}


def test_invalidating_before_anything_ran_is_harmless(ws):
    ws.invalidate_from("hands")
    assert ws.status() == {}
    assert ws.step_state("hands") == "waiting"


def test_the_review_survives_everything_the_analysis_does(ws):
    assert ws.review() == {}
    review = {"task": "9HPT", "hand": "left", "note": "needed help with the last peg", "marks": [{"t": 12.4, "label": "dropped a peg"}]}
    ws.save_review(review)
    for step in STEPS:
        ws.mark(step, "done")
    ws.invalidate_from(STEPS[0])
    ws.mark("video", "failed", "disk full")
    assert ws.review() == review
    assert json.loads(ws.path("review.json").read_text()) == review


def test_written_json_replaces_the_old_file_and_leaves_nothing_behind(tmp_path):
    path = tmp_path / "result.json"
    write_json(path, {"value": 1})
    write_json(path, {"value": 2, "text": "résumé"})
    assert read_json(path) == {"value": 2, "text": "résumé"}
    assert [p.name for p in tmp_path.iterdir() if p.name != "settings.json"] == ["result.json"]


def test_a_reader_sees_the_old_file_until_the_new_one_is_complete(tmp_path, monkeypatch):
    path = tmp_path / "status.json"
    write_json(path, {"hands": "old"})
    seen = {}
    real_replace = os.replace

    def watch(source, target):
        # At the moment of the swap the new content is complete, in another file,
        # and the file readers open still holds the old content.
        seen["new"] = json.loads(Path(source).read_text())
        seen["old"] = read_json(path)
        real_replace(source, target)

    monkeypatch.setattr(workspace.os, "replace", watch)
    write_json(path, {"hands": "new"})
    assert seen == {"new": {"hands": "new"}, "old": {"hands": "old"}}
    assert read_json(path) == {"hands": "new"}


def test_a_write_that_fails_leaves_the_old_file_intact(tmp_path, monkeypatch):
    path = tmp_path / "result.json"
    write_json(path, {"value": 1})
    # JSON has no way to write "not a number"; such a result must be refused, not written as invalid JSON.
    with pytest.raises(ValueError):
        write_json(path, {"value": float("nan")})
    assert read_json(path) == {"value": 1}

    def fail(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(workspace.os, "replace", fail)
    with pytest.raises(OSError):
        write_json(path, {"value": 2})
    assert read_json(path) == {"value": 1}


def test_a_file_held_open_by_a_reader_is_replaced_once_the_reader_lets_go(tmp_path, monkeypatch):
    # On Windows a file another thread has open cannot be replaced, and os.replace says so with PermissionError.
    path = tmp_path / "status.json"
    write_json(path, {"hands": "old"})
    real_replace, refused = os.replace, []

    def busy(source, target):
        if len(refused) < 3:
            refused.append(target)
            raise PermissionError(13, "The process cannot access the file because it is being used by another process")
        real_replace(source, target)

    monkeypatch.setattr(workspace.os, "replace", busy)
    monkeypatch.setattr(workspace, "REPLACE_WAIT_S", 0.0)
    write_json(path, {"hands": "new"})
    assert len(refused) == 3 and read_json(path) == {"hands": "new"}
    # A file that stays in use is reported after the last try, and the old content stays.
    def always_busy(source, target):
        refused.append(target)
        raise PermissionError(13, "in use")

    refused.clear()
    monkeypatch.setattr(workspace.os, "replace", always_busy)
    with pytest.raises(PermissionError):
        write_json(path, {"hands": "newer"})
    assert len(refused) == workspace.REPLACE_TRIES and read_json(path) == {"hands": "new"}


def test_a_review_is_changed_in_one_step_and_only_when_there_is_a_change(ws):
    ws.save_review({"note": "tired", "trial_start_s": 1.0})
    before, after = ws.update_review(lambda review: {**review, "trial_start_s": 1.5})
    assert before == {"note": "tired", "trial_start_s": 1.0} and after == ws.review() == {"note": "tired", "trial_start_s": 1.5}
    written = ws.path("review.json").stat().st_mtime_ns
    assert ws.update_review(lambda review: None) == (after, after) and ws.path("review.json").stat().st_mtime_ns == written


def test_a_missing_or_damaged_file_reads_as_the_default(tmp_path):
    assert read_json(tmp_path / "absent.json") is None
    assert read_json(tmp_path / "absent.json", {"fallback": True}) == {"fallback": True}
    (tmp_path / "damaged.json").write_text('{"value": 1')
    assert read_json(tmp_path / "damaged.json", "default") == "default"
    # A damaged status file means every step is waiting again, not a crash.
    ws = Workspace(tmp_path)
    (tmp_path / "status.json").write_text("{")
    assert ws.step_state("hands") == "waiting"
