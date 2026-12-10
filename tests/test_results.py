"""What the web app receives for a recording: tracking summary, quality panel, binary series."""

import json
import warnings

import numpy as np
import pytest

from synthetic import FRONT, SIDE, WORK_CENTER, Hand, Quirks, sway, write_recording
from ue_assess import measures, pipeline, results, rom
from ue_assess.geometry.calibrate import table_from_camera
from ue_assess.io.data_folders import scan_data_folders
from ue_assess.io.recording import Gap, open_recording
from ue_assess.model import ESTIMATED, MEASURED, UNAVAILABLE, UNRELIABLE
from ue_assess.pose.fuse import INTERPOLATED, MISSING, ONE_VIEW, TWO_VIEWS, Hand3D, Skeleton3D
from ue_assess.pose.hand_models import PALM
from ue_assess.results import UNCERTAIN_MM, answered, assemble, name_cameras, quality_panel, tracking_runs
from ue_assess.tasks import BY_ANOTHER_PERSON
from ue_assess.tasks.bbt import OTHER_HAND
from ue_assess.workspace import STEP_VERSION, Workspace, write_json

STEP_S = 1.0 / 60.0

# tracking_runs warns about every instant that has no palm joint; one test below
# says so, the others are not about that.
pytestmark = pytest.mark.filterwarnings("ignore:All-NaN slice encountered:RuntimeWarning")


# ---------------------------------------------------------------------------
# tracking_runs
# ---------------------------------------------------------------------------


def palm_only(samples: int, palm_state: int, palm_error_mm: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """State and error of ``samples`` instants in which the palm joints are tracked one way and the fingers not at all."""
    state = np.full((samples, 21), MISSING, dtype=np.uint8)
    error = np.full((samples, 21), np.nan)
    state[:, list(PALM)] = palm_state
    error[:, list(PALM)] = palm_error_mm
    return state, error


def test_tracking_runs_label_each_stretch_and_meet_end_to_start():
    pieces = [
        palm_only(10, TWO_VIEWS),
        palm_only(10, ONE_VIEW),
        palm_only(5, INTERPOLATED),
        palm_only(5, MISSING, np.nan),
        palm_only(10, TWO_VIEWS, UNCERTAIN_MM + 5.0),
    ]
    state = np.concatenate([s for s, _ in pieces])
    error = np.concatenate([e for _, e in pieces])
    time = 2.0 + np.arange(len(state)) * STEP_S
    runs = tracking_runs(time, state, error)
    assert [label for _, _, label in runs] == ["two cameras", "one camera", "interpolated", "not tracked", "uncertain"]
    starts = [2.0 + n * STEP_S for n in (0, 10, 20, 25, 30)]
    assert [a for a, _, _ in runs] == pytest.approx(starts, abs=0.0006)
    # Each run ends where the next begins; the last ends one step after the last sample.
    assert [b for _, b, _ in runs] == pytest.approx(starts[1:] + [2.0 + 40 * STEP_S], abs=0.0006)


def test_tracking_is_judged_by_the_palm():
    time = np.arange(4) * STEP_S
    # Wrist and two knuckles are enough; two palm joints are not, whatever the fingers do.
    state = np.full((4, 21), MISSING, dtype=np.uint8)
    error = np.full((4, 21), 3.0)
    state[:2, [0, 5, 9]] = TWO_VIEWS
    state[2:, [0, 5]] = TWO_VIEWS
    state[2:, [6, 7, 8, 10, 11, 12]] = TWO_VIEWS
    runs = tracking_runs(time, state, error)
    assert [label for _, _, label in runs] == ["two cameras", "not tracked"]

    # A large error on the fingers does not make a well-tracked palm "uncertain".
    state, error = palm_only(3, TWO_VIEWS)
    state[:, 8], error[:, 8] = ONE_VIEW, 40.0
    assert [label for _, _, label in tracking_runs(np.arange(3) * STEP_S, state, error)] == ["two cameras"]


def test_tracking_runs_raise_no_warning_for_an_untracked_instant():
    state, error = palm_only(3, MISSING, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        tracking_runs(np.arange(3) * STEP_S, state, error)


# ---------------------------------------------------------------------------
# quality_panel
# ---------------------------------------------------------------------------


def a_result(*, cameras=(True, True), grade="good", tracking=((0.0, 20.0, "two cameras"),), camera_issues=(), recording_issues=(),
             trial=None, side="right", side_evidence=None, other_hand_s=0.0, task=None, task_hint=None, review=None,
             table_confirmed=(True, True), side_report=None, left_out=()) -> dict:
    """The parts of a result that the quality panel reads; one flag per camera says whether it is used for 3D.

    ``side_report`` is what the calibration reported on relating the side camera to the front one. ``left_out`` lists
    the cameras recorded but left out of the analysis (``recording.left_out``).
    """
    hands = [] if tracking is None else [{
        "index": 0, "side": side, "side_evidence": side_evidence or {"shape": 1.0, "detector_label": 0.9, "agree": True},
        "seconds_in_view": 20.0, "tested": True, "tracking": [list(run) for run in tracking],
    }]
    if other_hand_s:
        hands.append({"index": 1, "side": "left", "side_evidence": {"agree": None}, "seconds_in_view": other_hand_s, "tested": False,
                      "tracking": [[0.0, other_hand_s, "one camera"]]})
    if trial:
        task = {**(task or {}), "trial": {"start": trial[0], "end": trial[1]}}
    return {
        "cameras": [{"serial": f"90000000000{n + 1}", "used_for_3d": used, "issues": list(camera_issues) if n == 0 else []}
                    for n, used in enumerate(cameras)],
        "calibration": {"grade": grade, "reports": {"900000000002": side_report or {"grade": grade}},
                        "table_confirmed": {f"90000000000{n + 1}": said for n, said in enumerate(table_confirmed)}},
        "recording": {"issues": list(recording_issues), "task_hint": task_hint, "left_out": list(left_out)},
        "hands": hands,
        "tested_hand": {"index": 0 if hands else None, "side": (review or {}).get("hand") or side,
                        "source": "clinician" if (review or {}).get("hand") else "detected"},
        "task": task,
        "review": review or {},
    }


def item(panel: dict, key: str) -> dict:
    (found,) = [i for i in panel["items"] if i["key"] == key]
    return found


def test_two_cameras_that_agree_and_a_hand_tracked_throughout_are_measured():
    panel = quality_panel(a_result())
    assert panel["overall"] == MEASURED
    assert item(panel, "cameras")["status"] == MEASURED
    assert item(panel, "hand")["status"] == MEASURED
    assert "100%" in item(panel, "hand")["text"]
    assert [i["key"] for i in panel["items"]] == ["cameras", "hand"]


def test_one_camera_is_estimated():
    panel = quality_panel(a_result(cameras=(True,), grade="single", tracking=((0.0, 20.0, "one camera"),)))
    assert item(panel, "cameras")["status"] == ESTIMATED
    assert "one camera" in item(panel, "cameras")["text"]
    assert panel["overall"] == ESTIMATED


@pytest.mark.parametrize("cameras", [(True,), (True, False)], ids=["one recorded", "one of two related"])
def test_what_one_camera_costs_the_test_is_left_to_the_cameras_item(cameras):
    alone = "Only one camera saw the board, so no peg event could be confirmed by a second view."
    task = {"task": "9HPT", "selection": {"detected": "9HPT"}, "notes": [alone, "The board was moved at 12 s."], "remarks": []}
    panel = quality_panel(a_result(cameras=cameras, grade="single", tracking=((0.0, 20.0, "one camera"),), task=task))
    assert [i["text"] for i in panel["items"] if i["key"] == "task_note"] == ["The board was moved at 12 s."]
    # Where two cameras were used, what one of them alone saw is the test's to say.
    panel = quality_panel(a_result(task=task))
    assert [i["text"] for i in panel["items"] if i["key"] == "task_note"] == task["notes"]


def test_a_camera_left_out_of_the_analysis_is_named_with_why():
    side = {"serial": "900000000002", "why": "none of its 612 color images could be read"}
    panel = quality_panel(a_result(cameras=(True,), grade="single", tracking=((0.0, 20.0, "one camera"),), left_out=[side]))
    cameras = item(panel, "cameras")
    assert cameras["text"] == ("Camera 900000000002 was left out of the analysis: none of its 612 color images could be read. Only camera "
                               "900000000001 is used, so hand positions come from its depth sensor alone and are less exact.")
    # It is as estimated as a recording made with one camera.
    assert cameras["status"] == ESTIMATED and cameras["affects_score"] and panel["overall"] == ESTIMATED


@pytest.mark.parametrize("why, said", [
    ("hand", ": it saw a hand for longer (58 s against 41 s)."),
    ("table", ": the hand confirmed the table in its view, and not in the other camera's."),
    ("reference", ": both saw a hand for as long, and it is the reference camera."),
])
def test_the_camera_kept_alone_when_the_two_cannot_be_related_is_named_with_why(why, said):
    result = a_result(cameras=(False, True), grade="single")
    # The calibration files the report under the camera that was not kept (geometry.calibrate.keep_one_camera).
    result["calibration"]["reports"] = {"900000000001": {"grade": "poor", "kept": {
        "camera": "900000000002", "why": why, "hand_seconds": {"900000000001": 41.2, "900000000002": 57.9}}}}
    text = item(quality_panel(result), "cameras")["text"]
    assert text.startswith(f"The two cameras could not be related to each other in this recording, so only camera 900000000002 is used for 3D{said}")
    # Seconds that would round to the same number are shown to a tenth.
    result["calibration"]["reports"]["900000000001"]["kept"].update(why="hand", hand_seconds={"900000000001": 57.6, "900000000002": 57.9})
    assert ": it saw a hand for longer (57.9 s against 57.6 s)." in item(quality_panel(result), "cameras")["text"]


def test_cameras_are_called_by_their_names_only_when_the_result_is_shown():
    side = {"serial": "900000000002", "why": "none of its 612 color images could be read"}
    task = {"task": "9HPT", "selection": {"detected": "9HPT"}, "notes": ["Camera 900000000001 dropped 4 color frames during the timed part."],
            "remarks": []}
    result = a_result(cameras=(True,), grade="single", left_out=[side], task=task, camera_issues=("the video has gaps",),
                      review={"note": "Camera 900000000001 was knocked."})
    result["quality"] = quality_panel(result)
    stored = json.loads(json.dumps(result))
    shown = name_cameras(result, {"900000000001": "A", "900000000002": " window ", "123": "not in this recording"})
    assert (shown["cameras"][0]["name"], shown["recording"]["left_out"][0]["name"]) == ("A", "window")
    assert item(shown["quality"], "cameras")["text"] == ("Camera window was left out of the analysis: none of its 612 color images could be "
                                                         "read. Only camera A is used, so hand positions come from its depth sensor alone "
                                                         "and are less exact.")
    assert item(shown["quality"], "frames")["label"] == "Camera A"
    assert shown["task"]["notes"] == ["Camera A dropped 4 color frames during the timed part."]
    # What the clinician wrote stays as written, and the stored result is left as it was.
    assert shown["review"] == {"note": "Camera 900000000001 was knocked."} and result == stored
    # Without names nothing changes except that each camera reports having none.
    plain = name_cameras(result, {})
    assert plain["cameras"][0]["name"] is None and plain["quality"] == result["quality"]


def test_the_checks_that_ask_the_clinician_to_act_say_so_whatever_their_bearing_on_the_score():
    doubtful = {"shape": 1.0, "detector_label": -0.9, "agree": False}
    task = {"task": "BBT", "selection": {"detected": "BBT"}, "notes": [], "remarks": ["Some pegs were turned more than once."],
            "checks": ["The box was moved during the recording. Please check in the video that the compartments drawn stay on them."],
            "events": not_counted(OTHER_HAND)}
    panel = quality_panel(a_result(other_hand_s=4.0, side_evidence=doubtful, task=task, task_hint="9HPT", cameras=(True, False),
                                   table_confirmed=(True, False)))
    asking = [(i["key"], i["affects_score"]) for i in panel["items"] if i["asks"]]
    assert asking == [("cameras", True), ("table", True), ("side", False), ("other_hands", False), ("task", True), ("task_check", True)]
    assert {i["key"] for i in panel["items"] if not i["asks"]} == {"hand", "task_note"}
    # A hand whose side could not be determined at all asks too.
    assert item(quality_panel(a_result(side=None)), "side")["asks"]


def test_cameras_that_could_not_be_related_are_unreliable():
    panel = quality_panel(a_result(cameras=(True, False), grade="single", tracking=((0.0, 20.0, "one camera"),)))
    assert item(panel, "cameras")["status"] == UNRELIABLE
    assert "could not be related" in item(panel, "cameras")["text"]
    assert panel["overall"] == UNRELIABLE


def test_cameras_that_agree_only_roughly_are_estimated():
    checked = {"grade": "fair", "method": "hand keypoints on a shared table plane", "reprojection_px": 4.8, "held_out_reprojection_px": 5.1}
    panel = quality_panel(a_result(grade="fair", side_report=checked))
    assert item(panel, "cameras")["status"] == ESTIMATED and "agree only roughly" in item(panel, "cameras")["text"]
    assert panel["overall"] == ESTIMATED


def test_a_relation_that_could_not_be_checked_on_frames_left_out_is_not_said_to_agree():
    # Too few frames for the hold-out check: the grade rests on the fit alone.
    unchecked = {"grade": "fair", "method": "hand keypoints on a shared table plane", "reprojection_px": 5.5, "held_out_reprojection_px": None}
    cameras = item(quality_panel(a_result(grade="fair", side_report=unchecked)), "cameras")
    assert cameras["status"] == ESTIMATED and "agree" not in cameras["text"]
    assert "too briefly to check their relation on frames set aside" in cameras["text"]


@pytest.mark.parametrize("fit", [None, (2.4, 61)])
def test_a_relation_borrowed_from_another_recording_says_so(fit):
    note = ("The two cameras were related using the recording made 3 min earlier (recording_20261124_123254), because they saw too "
            "little of the hand together in this one. Both cameras stood at the same height and tilt in the two recordings"
            + (f", and the borrowed relation fits this recording's hand to {fit[0]:.1f} px." if fit else
               "; this recording itself offers nothing to check the relation against."))
    borrowed = {"grade": "fair", "method": "another recording of the same visit", "borrowed_from": "recording_20261124_123254",
                "frames": fit[1] if fit else 0, "reprojection_px": fit[0] if fit else None, "note": note}
    cameras = item(quality_panel(a_result(grade="fair", side_report=borrowed)), "cameras")
    # Graded no better than "fair", as the calibration grades a borrowed relation, and never said to agree.
    assert cameras["status"] == ESTIMATED and "agree" not in cameras["text"]
    assert cameras["text"] == note + " Positions are usable but less exact than usual."


@pytest.mark.parametrize("tracked_s, status", [(19.0, MEASURED), (18.0, MEASURED), (15.0, ESTIMATED), (12.0, ESTIMATED), (10.0, UNRELIABLE), (0.0, UNRELIABLE)])
def test_hand_tracking_is_graded_by_the_share_of_time_tracked(tracked_s, status):
    panel = quality_panel(a_result(tracking=((0.0, tracked_s, "two cameras"), (tracked_s, 20.0, "not tracked"))))
    hand = item(panel, "hand")
    assert hand["status"] == status
    assert f"{100 * tracked_s / 20:.0f}%" in hand["text"]
    # Poor tracking weakens the movement measures, not the test score.
    assert not hand["affects_score"]
    assert panel["overall"] == MEASURED


def test_uncertain_stretches_do_not_count_as_tracked_and_every_tracked_kind_does():
    panel = quality_panel(a_result(tracking=((0.0, 5.0, "two cameras"), (5.0, 10.0, "one camera"), (10.0, 11.0, "interpolated"), (11.0, 20.0, "uncertain"))))
    hand = item(panel, "hand")
    assert hand["status"] == UNRELIABLE
    # The share says what it is of, so that a test's own seconds without the hand cannot be read against it.
    assert hand["text"] == ("The tested hand was tracked to within 15 mm for 55% of the recording (25% by both cameras). "
                            "Movement measures cover only the tracked part.")
    timed = item(quality_panel(a_result(tracking=((0.0, 19.0, "one camera"), (19.0, 20.0, "uncertain")), cameras=(True,), trial=(0.0, 20.0))), "hand")
    assert timed["text"] == "The tested hand was tracked to within 15 mm for 95% of the timed part."


def test_tracking_is_judged_within_the_trial_when_there_is_one():
    tracking = ((0.0, 4.0, "not tracked"), (4.0, 14.0, "two cameras"), (14.0, 20.0, "not tracked"))
    assert item(quality_panel(a_result(tracking=tracking)), "hand")["status"] == UNRELIABLE
    assert item(quality_panel(a_result(tracking=tracking, trial=(4.0, 14.0))), "hand")["status"] == MEASURED
    assert item(quality_panel(a_result(tracking=tracking, trial=(2.0, 14.0))), "hand")["status"] == ESTIMATED


def test_no_hand_is_unavailable():
    panel = quality_panel(a_result(tracking=None))
    assert item(panel, "hand")["status"] == UNAVAILABLE
    assert panel["overall"] == UNAVAILABLE


def test_frame_and_clock_issues_are_listed():
    panel = quality_panel(a_result(camera_issues=("the time stamps of the color images are not in increasing order",),
                                   recording_issues=("The cameras did not share a clock.",)))
    frames = item(panel, "frames")
    assert frames["status"] == ESTIMATED and not frames["affects_score"]
    assert frames["label"] == "Camera 900000000001" and frames["text"] == "The time stamps of the color images are not in increasing order."
    clock = item(panel, "clock")
    assert clock["status"] == ESTIMATED and clock["affects_score"]
    assert panel["overall"] == ESTIMATED


def test_a_doubtful_side_is_pointed_out_without_bearing_on_the_score():
    panel = quality_panel(a_result(side_evidence={"shape": 1.0, "detector_label": -0.9, "agree": False}))
    assert item(panel, "side")["status"] == ESTIMATED and item(panel, "side")["asks"]
    assert panel["overall"] == MEASURED


def not_counted(why: str, n: int = 1, at: float = 2.0) -> list[dict]:
    """``n`` events of a test, a second apart from ``at`` on, that are listed and not counted, for ``why``."""
    return [{"kind": "transfer", "time": at + k, "evidence": {"counted": False, "why_not_counted": why}} for k in range(n)]


def test_another_hand_merely_in_view_is_not_reported():
    # Most often the patient's own other hand, resting: nothing to ask, nothing to report.
    task = {"task": "BBT", "trial": {"start": 1.0, "end": 61.0}, "attempts": [{"start": 1.0, "end": 61.0, "by": "unknown"}],
            "events": not_counted("before the start of the timed part")}
    panel = quality_panel(a_result(other_hand_s=40.0, task=task))
    assert "other_hands" not in [i["key"] for i in panel["items"]]


def test_another_hand_at_work_in_the_timed_part_is_asked_about():
    # An examiner showed how before the test, and their hand, then another hand, also carried blocks during it, the first
    # and the last of these as the timed part began and ended.
    task = {"task": "BBT", "trial": {"start": 20.0, "end": 80.0},
            "attempts": [{"start": 2.5, "end": 9.04, "by": "another person"}, {"start": 20.0, "end": 80.0, "by": "patient"}],
            "events": not_counted(BY_ANOTHER_PERSON, 3, at=3.0) + not_counted(BY_ANOTHER_PERSON, 3, at=20.0) + not_counted(OTHER_HAND, at=80.0)}
    other = item(quality_panel(a_result(other_hand_s=12.0, task=task)), "other_hands")
    assert other["text"] == ("3 events in the timed part were made by another person's hand and are not counted. 1 event in the timed "
                             "part was made by another hand than the one doing the test and is not counted. Please check in the video "
                             "whether another hand helped with the test.")
    assert other["asks"] and not other["affects_score"] and other["status"] == ESTIMATED
    # Events of another hand alone are asked about too, and so is the patient's own other hand doing test work. Where the
    # timed part is not known, they are asked about wherever they are.
    alone = item(quality_panel(a_result(task={"task": "BBT", "events": not_counted(OTHER_HAND, 2)})), "other_hands")
    assert alone["text"].startswith("2 events on the timeline were made by another hand than the one doing the test")
    # A timed part without an end, cut short by the recording, runs to the end of the recording.
    running = {"task": "9HPT", "trial": {"start": 20.0, "end": None}, "events": not_counted(BY_ANOTHER_PERSON, at=95.0)}
    assert item(quality_panel(a_result(task=running)), "other_hands")["text"].startswith("1 event in the timed part was made by another person's")


def test_what_another_hand_did_outside_the_timed_part_is_not_asked_about():
    # The examiner's attempt and carries before the test, another hand's carry after it: a demonstration and what
    # followed the test, which the timeline and the attempts show.
    task = {"task": "BBT", "trial": {"start": 20.0, "end": 80.0},
            "attempts": [{"start": 2.5, "end": 9.04, "by": "another person"}, {"start": 20.0, "end": 80.0, "by": "patient"}],
            "events": not_counted(BY_ANOTHER_PERSON, 3, at=3.0) + not_counted(OTHER_HAND, at=80.5)}
    assert "other_hands" not in [i["key"] for i in quality_panel(a_result(other_hand_s=12.0, task=task))["items"]]


def test_another_hand_is_not_asked_about_where_the_test_already_gives_the_count():
    task = {"task": "BBT", "trial": {"start": 20.0, "end": 80.0},
            "events": not_counted(BY_ANOTHER_PERSON, 2, at=30.0) + not_counted(OTHER_HAND, at=40.0),
            "remarks": ["1 block came over the partition while the fingertips stayed on the side of the blocks. By the rules of the test "
                        "these are not counted.",
                        "2 carries were made by another person's hand, plainly larger or smaller than the one doing the test: listed, not counted."]}
    # What the test does not give is still told, with the request; a remark with the same count about something else
    # does not give it.
    other = item(quality_panel(a_result(other_hand_s=12.0, task=task)), "other_hands")
    assert other["text"] == ("1 event in the timed part was made by another hand than the one doing the test and is not counted. Please check "
                             "in the video whether another hand helped with the test.")
    # Once the test reports both counts, nothing is left to say.
    task["remarks"].append("1 carry was made by another hand than the one doing the test: listed, not counted.")
    assert "other_hands" not in [i["key"] for i in quality_panel(a_result(other_hand_s=12.0, task=task))["items"]]
    # A note with another count, here over the whole recording, is not the same statement.
    task["remarks"][1] = task["remarks"][1].replace("2 carries were", "3 carries were")
    assert item(quality_panel(a_result(other_hand_s=12.0, task=task)), "other_hands")["text"].startswith("2 events in the timed part were made by "
                                                                                                         "another person's hand")


def test_where_the_test_asks_who_did_it_another_persons_hand_is_not_asked_about_again():
    who = "Two people's hands worked at the box; the larger was taken as the patient's. Please check who did the test."
    task = {"task": "BBT", "trial": {"start": 2.0, "end": 62.0}, "checks": [who], "events": not_counted(BY_ANOTHER_PERSON, 3, at=11.0)}
    panel = quality_panel(a_result(other_hand_s=12.0, task=task))
    assert [(i["key"], i["text"]) for i in panel["items"] if i["asks"]] == [("task_check", who)]


def test_a_check_of_the_test_asks_and_bears_on_the_score_like_a_note():
    check = "The hand at the pegs was recognized as the left one at 3 events and as the right one at 5. Please check whether both hands were used."
    task = {"task": "FDT", "outcome": {"value": 21.0, "unit": "s", "status": MEASURED, "reasons": []}, "checks": [check],
            "notes": ["A note."], "remarks": ["A remark."]}
    panel = quality_panel(a_result(task=task))
    test = [(i["key"], i["text"], i["affects_score"], i["asks"]) for i in panel["items"] if i["label"] == "Test"]
    assert test == [("task_check", check, True, True), ("task_note", "A note.", True, False), ("task_note", "A remark.", False, False)]
    assert item(panel, "task_check")["status"] == ESTIMATED and panel["overall"] == ESTIMATED
    # Without a test there is no score, which the check shares.
    assert item(quality_panel(a_result(task={"task": None, "checks": [check]})), "task_check")["status"] == UNAVAILABLE


def test_a_request_the_review_answers_no_longer_asks_while_the_result_waits_to_be_read_again():
    doubtful = {"shape": 1.0, "detector_label": -0.9, "agree": False}
    task = {"task": "BBT", "selection": {"detected": "BBT"}, "checks": ["Please check who did the test."]}
    # Assembled before the clinician chose: both ask.
    panel = quality_panel(a_result(side_evidence=doubtful, task=task, task_hint="9HPT"))
    assert item(panel, "side")["asks"] and item(panel, "task")["asks"]
    # The clinician chose the hand: that item stays, stops asking, and states what it found without the request; the
    # others still ask.
    shown = answered(panel, {"hand": "left"})
    assert [(i["key"], i["asks"]) for i in shown["items"]] == [(i["key"], i["asks"] and i["key"] != "side") for i in panel["items"]]
    assert item(shown, "side") == {**item(panel, "side"), "asks": False,
                                   "text": "The shape of the hand and the detector disagree on whether this is a left or a right hand."}
    # Then the test: neither asks; a check of the test is not answered by either.
    shown = answered(panel, {"hand": "left", "task": "9HPT"})
    assert [i["key"] for i in shown["items"] if i["asks"]] == ["task_check"]
    assert item(shown, "task")["text"] == "The folder name says 9HPT but the video looks like BBT."
    assert shown["overall"] == panel["overall"]
    # A note or the clinician's own score answers nothing.
    assert answered(panel, {"note": "tired", "hand": None}) == panel


def test_where_no_apparatus_was_found_choosing_the_test_answers_the_request_to_check_which_it_is():
    note, check = pipeline.no_apparatus(None)
    panel = quality_panel(a_result(task={"task": None, "notes": [note], "checks": [check]}))
    asked = item(panel, "task")
    assert (asked["label"], asked["text"], asked["asks"], asked["affects_score"]) == ("Test", check, True, True)
    shown = item(answered(panel, {"task": "BBT"}), "task")
    assert not shown["asks"] and shown["text"] == "The software asked for a check in the video of which test the recording shows, if any."
    # Where the apparatus of a test that was chosen could not be found, the check is of what the cameras see.
    note, check = pipeline.no_apparatus("BBT")
    assert item(answered(quality_panel(a_result(task={"task": None, "notes": [note], "checks": [check]})), {"task": "BBT"}), "task_check")["asks"]


def test_a_side_that_could_not_be_told_is_asked_for_until_the_clinician_names_it():
    undecided = {"shape": 0.0, "detector_label": 0.0, "agree": None}
    asked = item(quality_panel(a_result(side="unknown", side_evidence=undecided)), "side")
    assert asked["status"] == ESTIMATED and "choose the hand" in asked["text"]
    for evidence in (undecided, {"shape": 1.0, "detector_label": -0.9, "agree": False}):
        settled = quality_panel(a_result(side="unknown", side_evidence=evidence, review={"hand": "left"}))
        assert "side" not in [i["key"] for i in settled["items"]]


def test_a_folder_name_that_disagrees_with_the_video_is_pointed_out_until_the_clinician_decides():
    task = {"task": "BBT", "selection": {"detected": "BBT"}, "notes": ["The recording ends before the last peg is back in the dish."]}
    panel = quality_panel(a_result(task=task, task_hint="9HPT"))
    assert "9HPT" in item(panel, "task")["text"] and "BBT" in item(panel, "task")["text"]
    assert item(panel, "task_note")["text"] == task["notes"][0]
    assert panel["overall"] == ESTIMATED
    decided = quality_panel(a_result(task=task, task_hint="9HPT", review={"task": "BBT"}))
    assert "task" not in [i["key"] for i in decided["items"]]


def test_a_table_the_hand_did_not_work_on_makes_the_recording_unreliable():
    panel = quality_panel(a_result(table_confirmed=(True, False)))
    assert item(panel, "table")["status"] == UNRELIABLE and panel["overall"] == UNRELIABLE
    # No hand to judge by is not a finding.
    assert "table" not in [i["key"] for i in quality_panel(a_result(table_confirmed=(True, None)))["items"]]


def test_a_recording_is_trusted_no_further_than_its_score():
    def scored(status):
        return {"task": "BBT", "outcome": {"value": 47.0, "unit": "blocks", "status": status, "reasons": []}}
    # Cameras and tracking are fine; the score rests on an inferred start.
    assert quality_panel(a_result(task=scored(ESTIMATED)))["overall"] == ESTIMATED
    assert quality_panel(a_result(task=scored(UNRELIABLE)))["overall"] == UNRELIABLE
    # A check that affects the score counts as well, whichever is worse.
    assert quality_panel(a_result(task=scored(MEASURED), cameras=(True, False)))["overall"] == UNRELIABLE


def test_a_remark_of_the_test_is_shown_without_lowering_the_overall_status():
    short = "The side camera dropped 2 color frames during the timed part, in gaps of a tenth of a second or less."
    during = ("Of the depth images needed to read the test, 1 taken by the side camera during the timed part could not be read and was "
              "treated as showing nothing.")
    task = {"task": "BBT", "outcome": {"value": 47.0, "unit": "blocks", "status": MEASURED, "reasons": []}, "notes": [], "remarks": [short]}
    panel = quality_panel(a_result(task=task))
    assert item(panel, "task_note")["text"] == short and not item(panel, "task_note")["affects_score"]
    assert panel["overall"] == MEASURED
    # A note can change the score.
    panel = quality_panel(a_result(task={**task, "notes": [during]}))
    assert [(i["text"], i["affects_score"]) for i in panel["items"] if i["key"] == "task_note"] == [(during, True), (short, False)]
    assert panel["overall"] == ESTIMATED


def test_a_recording_in_which_no_test_was_recognized_has_nothing_to_trust():
    panel = quality_panel(a_result(task={"task": None, "notes": ["No test apparatus was recognized on the table."]}))
    assert item(panel, "task_note")["status"] == UNAVAILABLE and panel["overall"] == UNAVAILABLE


# ---------------------------------------------------------------------------
# assemble
# ---------------------------------------------------------------------------

RIGHT = Hand("right", sway(WORK_CENTER, (0.10, 0.09, 0.02), 3.0))
LEFT = Hand("left", sway((0.50, -0.14, 0.12), (0.03, 0.03, 0.01), 2.0))
# Instants at which the right hand is not tracked, and the one joint of the left hand whose error is beyond what a byte holds.
LOST = slice(10, 15)
HUGE_ERROR_AT = (3, 8)


def assembled(tmp_path, *, review=None, unlinked=False, left_side="left", task=None, side_lag_s=0.0, stand_ins=(), unreadable_depth=None,
              versions=None, unreadable_for_hands=None, seconds=0.5, measured=False):
    """Run ``assemble`` on a small recording with a hand-made skeleton of two hands; return what went in and came out.

    ``side_lag_s`` makes the side camera's time stamps read that much later than its pictures were taken, and the
    calibration puts that right as a perfect calibration would. ``stand_ins`` are the front camera's color frames
    whose image the preview video could not read, ``unreadable_depth`` the depth frames by camera that the
    calibration could not read, ``unreadable_for_hands`` how many depth images per camera the reconstruction of the
    hands could not read, and ``versions`` the code version each step is recorded to have run with. The skeleton
    lasts ``seconds`` (the pictures half a second, whatever it is), and with ``measured`` the measures step has run.
    """
    folder = tmp_path / "data" / "P1" / "9HPT" / "recording_20261124_123457"
    truth = write_recording(folder, frames=30, scale=0.25, quirks=Quirks(timestamp_lag_s={SIDE: side_lag_s}))
    (entry,) = scan_data_folders([tmp_path / "data"])[0].recordings
    recording = open_recording(folder)
    ws = Workspace.for_recording(tmp_path / "library", entry.patient, entry.id)
    ws.folder.mkdir(parents=True)

    rig = truth.rig()
    if unlinked:
        # What the calibration leaves when a camera could not be tied to the reference: its own table frame.
        rig.unlinked = [SIDE]
        rig.world_from_camera[SIDE] = table_from_camera(rig.table_plane[SIDE])
    for serial, camera in recording.cameras.items():
        # What the preview video step leaves: the camera's own time of each picture.
        write_json(ws.video(serial).with_suffix(".json"), {"fps": 60, "times": [round(float(t), 4) for t in camera.color_time],
                                                           "stand_ins": list(stand_ins) if serial == FRONT else []})
    rig.unreadable_depth = unreadable_depth or {}
    rig.save(ws.path("calibration.json"))
    if versions:
        for step in versions:
            ws.mark(step, "done")
        write_json(ws.status_path, {step: {**entry, "version": versions[step]} for step, entry in ws.status().items()})
    if task:
        write_json(ws.path("task.json"), task)

    time = np.arange(0.0, seconds, STEP_S)
    scene_time = truth.scene_time(FRONT, time)
    right = Hand3D("right", {"shape": 1.0, "detector_label": 0.9, "agree": True}, RIGHT.joints(scene_time),
                   np.full((len(time), 21), 3.0), np.full((len(time), 21), TWO_VIEWS, np.uint8), np.zeros((len(time), 21), bool))
    right.xyz[LOST], right.error_mm[LOST], right.state[LOST] = np.nan, np.nan, MISSING
    left = Hand3D(left_side, {"shape": -1.0, "detector_label": -0.9, "agree": True}, LEFT.joints(scene_time),
                  np.full((len(time), 21), 12.6), np.full((len(time), 21), ONE_VIEW, np.uint8), np.zeros((len(time), 21), bool))
    left.xyz[15:], left.error_mm[15:], left.state[15:] = np.nan, np.nan, MISSING
    left.error_mm[HUGE_ERROR_AT] = 300.0
    skeleton = Skeleton3D(time, [right, left], cameras_used=[FRONT] if unlinked else [FRONT, SIDE], rejected_s=0.26,
                          unreadable_depth=unreadable_for_hands or {})
    skeleton.save(ws.path("skeleton.npz"))
    if review:
        ws.save_review(review)
    if measured:
        write_json(ws.path("measures.json"), measures.compute(skeleton, task, review or {}))

    result = assemble(entry, recording, ws)
    return truth, recording, ws, skeleton, result


def series(ws, description: dict) -> np.ndarray:
    return np.fromfile(ws.path(description["file"]), dtype=description["dtype"]).reshape(description["shape"])


def test_the_result_file_holds_what_assemble_returns(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path)
    assert json.loads(ws.path("result.json").read_text()) == json.loads(json.dumps(result))
    assert result["recording"]["patient"] == "P1"
    assert result["recording"]["name"] == "recording_20261124_123457"
    assert result["recording"]["task_hint"] == "9HPT"
    assert result["recording"]["duration_s"] == pytest.approx(recording.duration, abs=0.006)
    assert result["calibration"] == {"grade": "good", "reference": FRONT, "reports": {SIDE: {"grade": "good"}}, "unlinked": [],
                                     "table_confirmed": {}}
    assert result["quality"]["overall"] == MEASURED
    for listed, (serial, camera) in zip(result["cameras"], recording.cameras.items()):
        assert listed["serial"] == serial
        assert listed["frames"] == camera.n_color
        assert (listed["width"], listed["height"]) == (truth.cameras[serial].color.width, truth.cameras[serial].color.height)
        assert listed["used_for_3d"]
        assert listed["position"] == pytest.approx(truth.cameras[serial].color.t, abs=1e-4)
        assert listed["video"] is None  # no preview video has been made


def test_the_skeleton_series_have_the_stated_shapes_and_content(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path)
    samples, hands = len(skeleton.time), 2
    described = result["series"]["skeleton"]
    assert described["shape"] == [samples, hands, 21, 3] and described["dtype"] == "float32"
    assert described["t0"] == skeleton.time[0] and described["dt"] == pytest.approx(STEP_S)
    assert ws.path("skeleton.f32").stat().st_size == samples * hands * 21 * 3 * 4
    xyz = series(ws, described)
    for h, hand in enumerate(skeleton.hands):
        assert np.array_equal(xyz[:, h], hand.xyz.astype(np.float32), equal_nan=True)
    assert np.isnan(xyz[LOST, 0]).all()

    described = result["series"]["skeleton_quality"]
    assert described["shape"] == [samples, hands, 21, 2] and described["dtype"] == "uint8"
    assert ws.path("skeleton_quality.u8").stat().st_size == samples * hands * 21 * 2
    quality = series(ws, described)
    for h, hand in enumerate(skeleton.hands):
        assert np.array_equal(quality[:, h, :, 0], hand.state)
    assert (quality[0, 0, :, 1] == 3).all() and quality[0, 1, 0, 1] == 12
    # An error too large for a byte, and the error of a joint that is not there, are both written as 255.
    assert quality[HUGE_ERROR_AT[0], 1, HUGE_ERROR_AT[1], 1] == 255
    assert (quality[LOST, 0, :, 1] == 255).all()


def test_the_overlay_puts_each_hand_where_each_camera_saw_it(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path)
    known_until = skeleton.time[-1]
    for serial, camera in recording.cameras.items():
        described = result["series"]["overlay"][serial]
        assert described["shape"] == [camera.n_color, 2, 21, 2] and described["dtype"] == "float32"
        assert ws.path(f"overlay_{serial}.f32").stat().st_size == camera.n_color * 2 * 21 * 2 * 4
        overlay = series(ws, described)
        scene_time = truth.scene_time(serial, camera.color_time)
        expected = truth.cameras[serial].color.project(RIGHT.joints(scene_time))
        # Away from the instants at which the hand was lost, and within the time the skeleton covers.
        lost_from, lost_to = skeleton.time[LOST.start] - STEP_S, skeleton.time[LOST.stop] + STEP_S
        tracked = ((camera.color_time < lost_from) | (camera.color_time > lost_to)) & (camera.color_time <= known_until)
        assert tracked.sum() >= 5
        # The skeleton is stored in single precision and read off between two samples; a tenth of a pixel covers both.
        assert overlay[tracked, 0] == pytest.approx(expected[tracked], abs=0.1)
        inside_gap = (camera.color_time > skeleton.time[LOST.start]) & (camera.color_time < skeleton.time[LOST.stop - 1])
        assert np.isnan(overlay[inside_gap, 0]).all()
        # The left hand disappears for good a quarter of a second in.
        assert np.isnan(overlay[camera.color_time > skeleton.time[15], 1]).all()


def test_hands_are_listed_with_their_time_in_view_and_tracking(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path)
    right, left = result["hands"]
    assert (right["index"], right["side"], right["tested"]) == (0, "right", True)
    assert (left["index"], left["side"], left["tested"]) == (1, "left", False)
    assert right["seconds_in_view"] == pytest.approx(25 * STEP_S, abs=0.05)
    assert [label for _, _, label in right["tracking"]] == ["two cameras", "not tracked", "two cameras"]
    assert [label for _, _, label in left["tracking"]] == ["one camera", "not tracked"]
    assert right["tracking"][1][:2] == pytest.approx([10 * STEP_S, 15 * STEP_S], abs=0.0006)
    assert result["tested_hand"] == {"index": 0, "side": "right", "source": "detected", "detected_side": "right"}
    assert result["uncertain_mm"] == UNCERTAIN_MM


def test_the_clinician_decides_which_hand_was_tested(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path, review={"hand": "left"})
    assert result["tested_hand"] == {"index": 1, "side": "left", "source": "clinician", "detected_side": "left"}
    assert [hand["tested"] for hand in result["hands"]] == [False, True]
    assert result["review"] == {"hand": "left"}


def test_the_clinicians_word_on_the_side_overrules_the_detected_side(tmp_path):
    # Both hands were taken for right hands; the clinician says the test was done with the left.
    truth, recording, ws, skeleton, result = assembled(tmp_path, review={"hand": "left"}, left_side="right")
    assert result["tested_hand"]["source"] == "clinician"
    assert result["tested_hand"]["side"] == "left"
    # What the software had taken the hand for stays on record.
    assert result["tested_hand"]["detected_side"] == "right"


def test_the_hand_the_detector_saw_working_is_the_tested_one_whatever_side_it_was_taken_for(tmp_path):
    # The second hand in the list did the test; the clinician says it is the right hand, though it was taken for a left one.
    task = {"task": "9HPT", "working_hand": "right", "working_hand_index": 1}
    truth, recording, ws, skeleton, result = assembled(tmp_path, review={"hand": "right"}, task=task)
    assert result["tested_hand"] == {"index": 1, "side": "right", "source": "clinician", "detected_side": "left"}
    assert [hand["tested"] for hand in result["hands"]] == [False, True]


def test_an_index_that_names_no_tracked_hand_is_not_followed(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path, task={"task": "9HPT", "working_hand_index": 5})
    assert result["tested_hand"]["index"] == 0


def test_the_result_names_the_code_each_step_ran_with(tmp_path):
    # A step done by older code: the result says so rather than naming the code of today.
    older = {**STEP_VERSION, "task": STEP_VERSION["task"] - 1}
    *_, result = assembled(tmp_path, versions=older)
    assert result["versions"] == older


def test_images_that_could_not_be_read_are_reported_with_their_camera(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path, stand_ins=(3, 4), unreadable_depth={SIDE: [7]},
                                                       unreadable_for_hands={FRONT: 3})
    front, side = (next(c for c in result["cameras"] if c["serial"] == serial) for serial in (FRONT, SIDE))
    # Of the color images, all of which the preview video reads, the count over the whole recording; of the depth
    # images, those the calibration needed and those the reconstruction of the hands needed.
    color = f"2 of the camera's {recording.cameras[FRONT].n_color} color images could not be read; the video repeats a neighboring image in their place"
    depth = "Of the depth images needed for the camera calibration, 1 could not be read and was left out of it"
    hands = "Of the depth images needed to place the hands, 3 could not be read and were treated as showing nothing"
    assert front["issues"] == [color, hands] and side["issues"] == [depth]
    shown = [(i["label"], i["text"], i["affects_score"]) for i in result["quality"]["items"] if i["key"] == "frames"]
    assert shown == [(f"Camera {FRONT}", color[0].upper() + color[1:] + ".", False), (f"Camera {FRONT}", hands + ".", False),
                     (f"Camera {SIDE}", depth + ".", False)]


def test_once_the_timed_part_is_known_only_the_images_and_gaps_in_it_are_told(tmp_path):
    truth, recording, ws, skeleton, _ = assembled(tmp_path, stand_ins=(3, 4), unreadable_depth={SIDE: [7]}, unreadable_for_hands={FRONT: 3})
    (entry,) = scan_data_folders([tmp_path / "data"])[0].recordings
    # Two gaps in the front camera's video in which no frame was lost, and a longer one in which frames were lost,
    # which the reading of the test reports (pipeline.image_problems).
    taken = recording.cameras[FRONT].color_time
    recording.cameras[FRONT].gaps = [Gap("color", taken[1], taken[2], 0, counted=False), Gap("color", taken[5], taken[7], 0, counted=False),
                                     Gap("color", taken[2], taken[5], 2, counted=False)]
    hands = "Of the depth images needed to place the hands, 3 could not be read and were treated as showing nothing"
    depth = "Of the depth images needed for the camera calibration, 1 could not be read and was left out of it"

    def issues():
        result = assemble(entry, recording, ws)
        return [next(c for c in result["cameras"] if c["serial"] == serial)["issues"] for serial in (FRONT, SIDE)]
    # While the timed part is not known, all of them, over the whole recording.
    assert issues() == [[f"2 of the camera's {len(taken)} color images could not be read; the video repeats a neighboring image in their place",
                         f"the video has gaps of up to {taken[7] - taken[5]:.2f} s in which no frame was lost; times next to a gap are less exact",
                         hands], [depth]]
    # The timed part takes in the first four pictures, of which the fourth could not be read, and the first gap; the
    # fifth picture and the second gap come after it. The depth images the calibration and the hands needed are reported
    # wherever they were taken.
    write_json(ws.path("task.json"), {"task": None, "trial": {"start": 0.0, "end": float(taken[3] + taken[4]) / 2}})
    assert issues() == [["1 of the camera's 4 color images taken during the timed part could not be read; the video repeats a neighboring "
                         "image in its place",
                         f"during the timed part the video has gaps of up to {taken[2] - taken[1]:.2f} s in which no frame was lost; times "
                         "next to a gap are less exact", hands], [depth]]


def test_each_picture_of_a_video_is_timed_on_the_clock_the_cameras_share(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path, side_lag_s=0.1)
    front, side = (next(c for c in result["cameras"] if c["serial"] == serial) for serial in (FRONT, SIDE))
    assert front["video_times"] == pytest.approx(recording.cameras[FRONT].color_time, abs=1e-4)
    # The side camera's time stamps read 100 ms late: its pictures are shown that much earlier.
    assert truth.time_offset_s(SIDE) == pytest.approx(-0.1)
    assert side["video_times"] == pytest.approx(recording.cameras[SIDE].color_time - 0.1, abs=1e-4)


def test_the_overlay_follows_a_camera_whose_clock_lags(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path, side_lag_s=0.1)
    camera = recording.cameras[SIDE]
    overlay = series(ws, result["series"]["overlay"][SIDE])
    # Where the hand truly was when the side camera took each picture.
    expected = truth.cameras[SIDE].color.project(RIGHT.joints(truth.scene_time(SIDE, camera.color_time)))
    # Each picture's time on the skeleton's timeline, away from the instants at which the hand was lost.
    at = camera.color_time + truth.time_offset_s(SIDE)
    lost_from, lost_to = skeleton.time[LOST.start] - STEP_S, skeleton.time[LOST.stop] + STEP_S
    tracked = ((at < lost_from) | (at > lost_to)) & (at >= skeleton.time[0]) & (at <= skeleton.time[-1])
    assert tracked.sum() >= 5
    assert overlay[tracked, 0] == pytest.approx(expected[tracked], abs=0.1)


def test_a_camera_that_could_not_be_related_is_marked_as_unused(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path, unlinked=True)
    assert [camera["used_for_3d"] for camera in result["cameras"]] == [True, False]
    # Its place in the world frame is not known, so the result has none for it.
    assert result["cameras"][0]["position"] == pytest.approx(truth.cameras[FRONT].color.t, abs=1e-4) and result["cameras"][1]["position"] is None
    assert result["calibration"]["unlinked"] == [SIDE] and result["calibration"]["grade"] == "single"
    assert result["quality"]["overall"] == UNRELIABLE


def test_no_overlay_is_drawn_on_a_camera_whose_position_is_unknown(tmp_path):
    truth, recording, ws, skeleton, result = assembled(tmp_path, unlinked=True)
    overlay = result["series"]["overlay"]
    assert SIDE not in overlay or np.isnan(series(ws, overlay[SIDE])).all()


# ---------------------------------------------------------------------------
# Curves, cycles, phases and range of motion in the result
# ---------------------------------------------------------------------------


def test_the_curves_are_written_as_one_array_with_a_column_per_series(tmp_path):
    *_, ws, skeleton, result = assembled(tmp_path, seconds=6.0, measured=True)
    described = result["curves"]
    values = series(ws, described)
    assert described["file"] == "curves.f32" and values.shape == (described["samples"], len(described["series"]))
    assert described["t0"] == pytest.approx(skeleton.time[0], abs=1e-4) and described["dt"] == pytest.approx(1 / 30.0)
    assert described["t0"] + described["dt"] * (described["samples"] - 1) == pytest.approx(skeleton.time[-1], abs=described["dt"])
    keys = [entry["key"] for entry in described["series"]]
    assert len(set(keys)) == len(keys) and keys[0] == "wrist_speed" and "height" in keys and "rom_mcp_index" in keys
    # The speed curve the app has drawn so far is still there, and is the first column.
    speed = np.array(described["speed"]["values"], dtype=float)
    assert (described["speed"]["t0"], described["speed"]["dt"]) == (described["t0"], described["dt"])
    assert np.allclose(values[:, 0], speed, atol=1e-4, equal_nan=True) and np.isfinite(speed).sum() > 100
    assert described["units"] == read_measures(ws)["curves"]["units"]
    # The rigid hand of this recording keeps the angles it was built with.
    flat = rom.hand_angles(RIGHT.joints(np.zeros(1)), "right")
    for key in ("mcp_index", "pip_middle", "thumb_ip", "palm_turn"):
        column = values[:, keys.index(f"rom_{key}")]
        assert np.nanmedian(column) == pytest.approx(flat[key][0], abs=0.01), key


def read_measures(ws) -> dict:
    return json.loads(ws.path("measures.json").read_text())


def test_range_of_motion_is_in_the_result_and_among_its_measures(tmp_path):
    *_, ws, skeleton, result = assembled(tmp_path, seconds=6.0, measured=True)
    joints = {entry["key"]: entry for entry in result["rom"]["joints"]}
    assert list(joints) == [joint.key for joint in rom.JOINTS] and result["rom"]["notes"]
    flat = rom.hand_angles(RIGHT.joints(np.zeros(1)), "right")
    assert joints["pip_index"]["typical"] == pytest.approx(flat["pip_index"][0], abs=0.05)
    assert joints["pip_index"]["range"] == pytest.approx(0.0, abs=0.05) and joints["pip_index"]["series"] == "rom_pip_index"
    assert joints["pip_index"]["status"] in (MEASURED, ESTIMATED)
    listed = {m["key"]: m for m in result["measures"]}
    assert [m["key"] for m in result["measures"]][:len(read_measures(ws)["measures"])] == [m["key"] for m in read_measures(ws)["measures"]]
    assert listed["rom_pip_index_max"]["value"]["value"] == joints["pip_index"]["max"]
    assert listed["rom_pip_index_max"]["group"] == "Range of motion" and listed["rom_pip_index_max"]["value"]["unit"] == "deg"
    assert sum(m["group"] == "Range of motion" for m in result["measures"]) == 3 * len(rom.JOINTS)
    json.dumps(result, allow_nan=False)


def test_the_wrist_has_no_angle_where_the_depth_images_do_not_show_a_forearm(tmp_path):
    # The synthetic hand ends at the wrist: there is no arm behind it for the depth cameras to see.
    *_, ws, skeleton, result = assembled(tmp_path, seconds=6.0, measured=True)
    wrist = next(entry for entry in result["rom"]["joints"] if entry["key"] == "wrist_flexion")
    assert wrist["status"] == UNAVAILABLE and wrist["typical"] is None and "forearm could not be found" in wrist["reasons"][0]
    values = series(ws, result["curves"])
    assert np.isnan(values[:, [entry["key"] for entry in result["curves"]["series"]].index("rom_wrist_flexion")]).all()


def test_cycles_and_phases_are_passed_on_from_the_measures(tmp_path):
    from ue_assess.model import Event
    happened = [Event("insert", t, t - 0.02, t + 0.02).to_dict() for t in (1.0, 2.0, 3.5)]
    task = {"task": "9HPT", "events": happened, "trial": {"start": 0.5, "end": 5.5}, "working_hand": "right", "working_hand_index": 0}
    *_, ws, skeleton, result = assembled(tmp_path, seconds=6.0, measured=True, task=task)
    assert [(c["n"], c["kind"], c["t0"], c["t1"], c["uncertain"]) for c in result["cycles"]] == [
        (1, "insert", 0.5, 1.0, False), (2, "insert", 1.0, 2.0, False), (3, "insert", 2.0, 3.5, False)]
    assert result["phases"] == read_measures(ws)["phases"]
    assert all(set(phase) == {"t0", "t1", "kind"} and phase["kind"] in ("movement", "handling") for phase in result["phases"])


def test_a_result_put_together_before_the_measures_ran_has_the_series_and_no_cycles_or_phases(tmp_path):
    *_, ws, _, result = assembled(tmp_path)
    assert result["cycles"] == [] and result["phases"] == []
    assert "speed" not in result["curves"] and "units" not in result["curves"]
    assert series(ws, result["curves"]).shape == (result["curves"]["samples"], len(result["curves"]["series"]))
    assert len(result["rom"]["joints"]) == len(rom.JOINTS) and all(entry["status"] for entry in result["rom"]["joints"])


def test_the_forearm_fit_is_kept_and_made_again_only_when_what_it_was_made_from_changes(tmp_path, monkeypatch):
    truth, recording, ws, skeleton, result = assembled(tmp_path, seconds=6.0, measured=True)
    assert ws.path("forearm.npz").is_file()
    (entry,) = scan_data_folders([tmp_path / "data"])[0].recordings
    fits = []
    follow = rom.follow_forearm
    monkeypatch.setattr(rom, "follow_forearm", lambda *args, **kwargs: fits.append(1) or follow(*args, **kwargs))
    # Moving the start of the test recomputes the measures, not the forearm.
    ws.save_review({"trial_start_s": 1.0, "trial_end_s": 5.0})
    assert assemble(entry, recording, ws)["rom"]["joints"][5]["n"] < result["rom"]["joints"][5]["n"]
    assert fits == []
    # A skeleton that was built again is another hand to fit a forearm to.
    skeleton.hands[0].xyz[100:] += 0.001
    skeleton.save(ws.path("skeleton.npz"))
    assemble(entry, recording, ws)
    assert fits == [1]
    monkeypatch.setattr(rom, "FIT_VERSION", rom.FIT_VERSION + 1)
    assemble(entry, recording, ws)
    assert fits == [1, 1]

