"""Camera calibration, against synthetic recordings in which the cameras' positions are known."""

import dataclasses
import json
import shutil

import numpy as np
import pytest

from synthetic import FRONT, LAYOUTS, OPEN, SIDE, WIDTH, WORK_CENTER, Hand, detect, sway, write_recording
from ue_assess.geometry import calibrate
from ue_assess.geometry.calibrate import (
    FAIR, RigCalibration, calibrate_rig, check_relation, grade, interpolate_to, keep_one_camera, one_hand_keypoints, table_from_camera,
)
from ue_assess.geometry.camera import Intrinsics, Rigid
from ue_assess.geometry.plane import Plane
from ue_assess.io.recording import RecordingError, open_recording
from ue_assess.pose.extract import MAX_HANDS, Detections2D
from ue_assess.pose.fuse import build_skeleton

# The grade "good" asks for a hundred frames with the hand in both cameras and for
# enough of them in each of two alternating two-second blocks. 4.4 s at 30 frames a
# second gives that with the fewest images to write.
FRAMES, FPS = 132, 30.0
# Keypoint noise of each detector, pixels per axis, and how far the second detector
# places a joint from the first.
PIXEL_NOISE = 1.0
# How far the hand travels around the middle of the working area.
REACH = (0.10, 0.09, 0.02)

# How well the side camera must be placed. Seen from the hand, the two cameras are
# almost at right angles, but the hand covers little of either image, so keypoints
# alone leave the side camera free to slide along its line of sight: 13 mm (1 sd)
# for one pixel of noise on these 2,600 keypoint pairs. What holds it is the depth
# reading at each joint, taken to lie 8 mm in front of the joint center. The balls
# of the synthetic hand are read 6.5 to 7 mm in front, so about 1.5 mm of error is
# built in; the noise adds a few tenths. Three noise draws gave 0.8 to 1.3 mm and
# up to 0.1 degrees.
POSITION_TOLERANCE_M = 0.003
ANGLE_TOLERANCE_DEG = 0.3


def record(folder, hand):
    truth = write_recording(folder, (hand,), frames=FRAMES, fps=FPS)
    recording = open_recording(truth.folder)
    detections = {serial: detect(truth, serial, pixel_noise=PIXEL_NOISE, disagreement_px=PIXEL_NOISE, seed=n)
                  for n, serial in enumerate(recording.cameras)}
    return truth, recording, detections


def pose_error(rig: RigCalibration, truth, serial: str) -> tuple[float, float]:
    """Angle (degrees) and distance (meters) between a camera's calibrated and true pose."""
    found, true = rig.world_from_camera[serial], truth.cameras[serial].world_from_color
    return found.angle_to(true), float(np.linalg.norm(found.t - true.t))


def read_later(cameras: dict, detections: dict, serial: str, seconds: float) -> tuple[dict, dict]:
    """Cameras and detections as they would have been read had one camera stamped its frames ``seconds`` later."""
    camera, found = cameras[serial], detections[serial]
    cameras = {**cameras, serial: dataclasses.replace(camera, color_time=camera.color_time + seconds, depth_time=camera.depth_time + seconds)}
    detections = {**detections, serial: dataclasses.replace(found, time=found.time + seconds)}
    return cameras, detections


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """An open adult hand moving in a figure of eight in plain view of both cameras."""
    return record(tmp_path_factory.mktemp("calibration") / "rec", Hand("right", sway(WORK_CENTER, REACH, 3.0), **OPEN))


@pytest.fixture(scope="module")
def rig(scene):
    truth, recording, detections = scene
    return calibrate_rig(recording.cameras, detections, clock_shared=recording.clock_shared, reference=FRONT)


# ---------------------------------------------------------------------------
# The whole calibration
# ---------------------------------------------------------------------------


def test_the_cameras_are_related_with_a_second_hand_resting_on_the_table(tmp_path):
    # The other hand lies beside the working area for the whole recording, as when a child steadies the apparatus.
    still = lambda t: np.broadcast_to(np.array([WORK_CENTER[0] - 0.02, WORK_CENTER[1] + 0.22, 0.03]), (*np.shape(t), 3)).copy()  # noqa: E731
    hands = (Hand("right", sway(WORK_CENTER, REACH, 3.0), **OPEN), Hand("left", still, **OPEN))
    truth = write_recording(tmp_path / "rec", hands, frames=FRAMES, fps=FPS)
    recording = open_recording(truth.folder)
    detections = {serial: detect(truth, serial, pixel_noise=PIXEL_NOISE, disagreement_px=PIXEL_NOISE, seed=n)
                  for n, serial in enumerate(recording.cameras)}
    rig = calibrate_rig(recording.cameras, detections, clock_shared=recording.clock_shared, reference=FRONT)
    angle, distance = pose_error(rig, truth, SIDE)
    assert rig.unlinked == [] and rig.reports[SIDE]["grade"] == "good"
    assert distance < POSITION_TOLERANCE_M and angle < ANGLE_TOLERANCE_DEG


def test_each_camera_finds_the_table(scene, rig):
    truth, recording, detections = scene
    for serial, true in truth.rig().table_plane.items():
        found = rig.table_plane[serial]
        tilt = np.degrees(np.arccos(np.clip(found.normal @ true.normal, -1.0, 1.0)))
        # Depth is exact to half a millimeter per pixel and there are 200,000 pixels of table.
        assert tilt < 0.02
        assert found.d == pytest.approx(true.d, abs=0.0002)
        assert rig.plane_reports[serial]["inlier_fraction"] > 0.95


def test_the_world_frame_is_the_table_frame_of_the_reference_camera(scene, rig):
    truth, recording, detections = scene
    assert rig.reference == FRONT
    angle, distance = pose_error(rig, truth, FRONT)
    assert angle < 0.02 and distance < 0.0002
    assert rig.time_offset_s[FRONT] == 0.0


def test_the_second_camera_is_placed_where_it_stands(scene, rig):
    truth, recording, detections = scene
    angle, distance = pose_error(rig, truth, SIDE)
    assert distance < POSITION_TOLERANCE_M
    assert angle < ANGLE_TOLERANCE_DEG
    assert rig.unlinked == [] and rig.linked == [FRONT, SIDE]


def test_the_report_describes_the_rig_and_grades_it_good(scene, rig):
    truth, recording, detections = scene
    report = rig.reports[SIDE]
    assert rig.grade == "good" and report["grade"] == "good"
    assert report["frames"] >= 100
    front, side = truth.cameras[FRONT].color, truth.cameras[SIDE].color
    assert report["baseline_m"] == pytest.approx(np.linalg.norm(side.t - front.t), abs=POSITION_TOLERANCE_M)
    between_axes = np.degrees(np.arccos(front.R[:, 2] @ side.R[:, 2]))
    assert report["angle_between_cameras_deg"] == pytest.approx(between_axes, abs=ANGLE_TOLERANCE_DEG)
    # Two detectors with a pixel of noise each, averaged: the fit cannot be much better or worse than that.
    assert 0.2 < report["reprojection_px"] < 1.0
    assert 0.2 < report["held_out_reprojection_px"] < 1.0
    # The hand traveled 20 cm by 18 cm, and is itself some 10 cm across: the length along the way the hand spread most,
    # and the width across it.
    assert 20.0 < report["coverage_cm"][1] <= report["coverage_cm"][0] < 35.0


def test_no_time_offset_is_reported_where_there_is_none(scene, rig):
    assert rig.time_offset_s[SIDE] == 0.0
    assert rig.reports[SIDE]["time_offset_ms"] == 0.0


def test_a_delay_in_one_camera_s_time_stamps_is_found_from_the_moving_hand(scene):
    truth, recording, detections = scene
    cameras, shifted = read_later(recording.cameras, detections, SIDE, 0.025)
    rig = calibrate_rig(cameras, shifted, clock_shared=True, reference=FRONT)
    # The side camera's times must be moved back by the 25 ms to line up. The search
    # tries offsets 10 ms apart and refines between them, which is good to 2 or 3 ms.
    assert rig.time_offset_s[SIDE] == pytest.approx(-0.025, abs=0.003)
    assert rig.reports[SIDE]["time_offset_note"] == "estimated from hand motion"
    angle, distance = pose_error(rig, truth, SIDE)
    assert distance < POSITION_TOLERANCE_M and angle < ANGLE_TOLERANCE_DEG
    assert rig.grade == "good"


@pytest.fixture(scope="module")
def own_clocks(scene):
    """The scene as read from cameras that each count time from their own first frame."""
    truth, recording, detections = scene
    side = recording.cameras[SIDE]
    late = min(side.color_time[0], side.depth_time[0])
    cameras, shifted = read_later(recording.cameras, detections, SIDE, -late)
    return calibrate_rig(cameras, shifted, clock_shared=False, reference=FRONT), late


def test_cameras_without_a_shared_clock_are_aligned_roughly(own_clocks):
    rig, late = own_clocks
    # The side camera started 0.3 s after the front one; that much must be added to its times.
    assert rig.time_offset_s[SIDE] == pytest.approx(late, abs=0.02)
    assert rig.reports[SIDE]["time_offset_note"] == "estimated from hand motion"
    assert rig.unlinked == []


def test_cameras_without_a_shared_clock_are_aligned_as_well_as_those_with_one(own_clocks):
    rig, late = own_clocks
    assert rig.time_offset_s[SIDE] == pytest.approx(late, abs=0.003)


def test_too_little_time_with_the_hand_in_both_cameras_leaves_them_unlinked(scene):
    truth, recording, detections = scene
    # The side camera's detector finds the hand for half a second only.
    briefly = detect(truth, SIDE, pixel_noise=PIXEL_NOISE, missing=((0.0, 2.0), (2.5, 99.0)))
    rig = calibrate_rig(recording.cameras, {FRONT: detections[FRONT], SIDE: briefly}, clock_shared=True)
    # With no reference named, the camera with the lowest serial number is taken.
    assert rig.reference == FRONT
    assert rig.unlinked == [SIDE] and rig.linked == [FRONT]
    assert rig.grade == "single"
    assert rig.reports[SIDE]["grade"] == "poor" and rig.reports[SIDE]["note"]
    assert rig.time_offset_s[SIDE] == 0.0
    # The unlinked camera is not given a made-up place in the world: it keeps a table frame of its own.
    own_frame = table_from_camera(rig.table_plane[SIDE])
    assert rig.world_from_camera[SIDE].R == pytest.approx(own_frame.R) and rig.world_from_camera[SIDE].t == pytest.approx(own_frame.t)
    assert pose_error(rig, truth, FRONT)[1] < 0.0002


def test_a_child_sized_hand_calibrates_as_well_as_an_adult_one(tmp_path):
    # Wrist to middle knuckle 4.5 cm, as in a child of about five; everything else as in the scene above.
    truth, recording, detections = record(tmp_path / "rec", Hand("right", sway(WORK_CENTER, REACH, 3.0), length_m=0.045, **OPEN))
    rig = calibrate_rig(recording.cameras, detections, clock_shared=True, reference=FRONT)
    assert pose_error(rig, truth, SIDE)[1] < POSITION_TOLERANCE_M


def test_fingers_that_hide_each_other_from_one_camera_do_not_move_that_camera(tmp_path):
    # A solid hand in a loose grasp, palm down, fingers toward camera FRONT: camera
    # SIDE sees it edge on, and most of its depth readings land on the little finger.
    truth, recording, detections = record(tmp_path / "rec", Hand("right", sway(WORK_CENTER, REACH, 3.0), solid=True))
    rig = calibrate_rig(recording.cameras, detections, clock_shared=True, reference=FRONT)
    assert pose_error(rig, truth, SIDE)[1] < POSITION_TOLERANCE_M


def test_a_damaged_depth_image_is_left_out_and_noted(tmp_path, scene):
    truth, recording, detections = scene
    folder = shutil.copytree(truth.folder, tmp_path / "rec")
    side = open_recording(folder).cameras[SIDE]
    # One of the depth images read to find the table, cut short as by a full disk or an interrupted copy.
    damaged = int(np.linspace(0, side.n_depth - 1, 17)[4])
    side.depth_path(damaged).write_bytes(side.depth_path(damaged).read_bytes()[:200])
    copied = open_recording(folder)
    rig = calibrate_rig(copied.cameras, detections, clock_shared=copied.clock_shared, reference=FRONT)
    assert rig.unreadable_depth == {SIDE: [damaged]}
    assert rig.unlinked == [] and rig.reports[SIDE]["grade"] == "good"
    angle, distance = pose_error(rig, truth, SIDE)
    assert distance < POSITION_TOLERANCE_M and angle < ANGLE_TOLERANCE_DEG
    # With every depth image of a camera damaged there is no table to find, and the result says why.
    for path in folder.joinpath(SIDE).glob("depth_*.png"):
        path.write_bytes(path.read_bytes()[:200])
    with pytest.raises(RecordingError, match="depth files may be damaged"):
        calibrate_rig(copied.cameras, detections, clock_shared=copied.clock_shared, reference=FRONT)


def test_a_keypoint_that_lands_behind_a_camera_spoils_neither_the_grade_nor_the_file(tmp_path, scene):
    truth, recording, detections = scene
    side = detections[SIDE]
    k = next(i for i in range(len(side.time)) if all(np.isfinite(side.keypoints[m][i, 0]).all() for m in side.models))
    # Both models put one fingertip at the corner of the picture in one frame. With
    # the front camera's view of that fingertip, it triangulates behind a camera.
    keypoints = {m: side.keypoints[m].copy() for m in side.models}
    for m in side.models:
        keypoints[m][k, 0, 8] = (WIDTH - 5, 5)
    rig = calibrate_rig(recording.cameras, {**detections, SIDE: dataclasses.replace(side, keypoints=keypoints)},
                        clock_shared=True, reference=FRONT)
    assert rig.unlinked == [] and rig.reports[SIDE]["grade"] == "good"
    rig.save(tmp_path / "calibration.json")

    def refuse(token: str):
        raise ValueError(f"{token} is not JSON")

    saved = json.loads((tmp_path / "calibration.json").read_text(), parse_constant=refuse)
    assert 0.2 < saved["reports"][SIDE]["reprojection_px"] < 1.0


def test_camera_b_depth_is_read_at_its_frame_nearest_the_instant(scene, monkeypatch):
    truth, recording, detections = scene
    front, side = recording.cameras[FRONT], recording.cameras[SIDE]
    read = {}
    lift = calibrate.lift_with_depth

    def spy(camera, frames, *rest):
        read[camera.serial] = np.asarray(frames)
        return lift(camera, frames, *rest)

    monkeypatch.setattr(calibrate, "lift_with_depth", spy)
    planes = truth.rig().table_plane
    # The two cameras expose together; with the side camera's clock read 0.3 frame
    # periods later, each instant falls just after one of its frames.
    shift = 0.3 / FPS
    calibrate._build_problem(front, side, detections[FRONT], detections[SIDE], table_from_camera(planes[FRONT]),
                             table_from_camera(planes[SIDE]), shift, 400, {FRONT: set(), SIDE: set()})
    instants = front.color_time[read[FRONT]] + shift
    assert np.abs(side.color_time[read[SIDE]] - instants).max() == pytest.approx(0.3 / FPS)


def test_an_offset_is_still_taken_when_a_step_beside_the_minimum_cannot_be_measured(scene, monkeypatch):
    truth, recording, detections = scene
    cameras, shifted = read_later(recording.cameras, detections, SIDE, 0.025)
    build = calibrate._build_problem

    def build_except_at(cam_a, cam_b, det_a, det_b, table_a, table_b, shift_s, max_frames, unreadable):
        # Too few frames in common at 10 and 40 ms, the steps of the search on either side of the minimum.
        if unreadable is None and min(abs(shift_s - 0.01), abs(shift_s - 0.04)) < 1e-9:
            return None
        return build(cam_a, cam_b, det_a, det_b, table_a, table_b, shift_s, max_frames, unreadable)

    monkeypatch.setattr(calibrate, "_build_problem", build_except_at)
    rig = calibrate_rig(cameras, shifted, clock_shared=True, reference=FRONT)
    # Without the parabola through the minimum and its neighbors, the offset is the step of the search nearest it.
    assert rig.time_offset_s[SIDE] == pytest.approx(-0.025, abs=0.0051)
    assert rig.reports[SIDE]["time_offset_note"] == "estimated from hand motion"


def test_the_camera_that_saw_the_hand_longer_carries_a_recording_whose_cameras_cannot_be_related(scene):
    truth, recording, detections = scene
    # The reference camera's detector finds the hand for half a second only; the other camera sees it throughout.
    found = {FRONT: detect(truth, FRONT, pixel_noise=PIXEL_NOISE, missing=((0.0, 2.0), (2.5, 99.0))), SIDE: detections[SIDE]}
    rig = calibrate_rig(recording.cameras, found, clock_shared=True, reference=FRONT)
    assert rig.reference == FRONT and rig.unlinked == [SIDE]
    keep_one_camera(rig, found)
    assert rig.reference == SIDE and rig.linked == [SIDE] and rig.unlinked == [FRONT] and rig.grade == "single"
    # Positions are measured on the table below the camera kept, and times follow its clock; the other camera keeps a
    # table frame of its own and is placed nowhere in the world.
    for serial in (FRONT, SIDE):
        own = table_from_camera(rig.table_plane[serial])
        assert rig.world_from_camera[serial].R == pytest.approx(own.R) and rig.world_from_camera[serial].t == pytest.approx(own.t)
    assert rig.time_offset_s == {SIDE: 0.0, FRONT: 0.0}
    # The report of the attempt to relate the two is filed under the camera left out, with which camera was kept and why.
    assert list(rig.reports) == [FRONT] and rig.reports[FRONT]["grade"] == "poor"
    kept = rig.reports[FRONT]["kept"]
    assert kept["camera"] == SIDE and kept["why"] == "hand" and kept["hand_seconds"][SIDE] > 3.0 > 0.6 > kept["hand_seconds"][FRONT]
    # The hand is placed from that camera alone, at its height above the table.
    skeleton = build_skeleton(recording.cameras, found, rig)
    assert skeleton.cameras_used == [SIDE] and len(skeleton.hands) == 1
    true_height = np.median(truth.hands[0].joints(truth.scene_time(SIDE, skeleton.time))[:, 0, 2])
    assert np.nanmedian(skeleton.hands[0].xyz[:, 0, 2]) == pytest.approx(true_height, abs=0.01)


def test_a_camera_whose_table_the_hand_did_not_confirm_is_not_kept_however_long_it_saw_the_hand(scene):
    truth, recording, detections = scene
    found = {FRONT: detect(truth, FRONT, pixel_noise=PIXEL_NOISE, missing=((0.0, 2.0), (2.5, 99.0))), SIDE: detections[SIDE]}
    rig = calibrate_rig(recording.cameras, found, clock_shared=True, reference=FRONT)
    # What SIDE took for the table may be a wall or the floor.
    rig.plane_reports[SIDE]["confirmed_by_hand"] = False
    keep_one_camera(rig, found)
    assert rig.reference == FRONT and rig.unlinked == [SIDE] and rig.reports[SIDE]["kept"]["why"] == "table"


def test_of_two_cameras_that_saw_a_hand_for_as_long_the_reference_is_kept():
    def seen(frames: int) -> Detections2D:
        scores = np.zeros((10, MAX_HANDS, 21), np.float32)
        scores[:frames, 0] = 1.0
        keypoints = np.full((10, MAX_HANDS, 21, 2), np.nan, np.float32)
        return Detections2D(time=np.arange(10) / 30.0, frame=np.arange(10), keypoints={"mediapipe": keypoints}, scores={"mediapipe": scores},
                            handedness={"mediapipe": np.zeros((10, MAX_HANDS), np.float32)}, unreadable=np.zeros(10, bool))
    plane = Plane(np.array([0.0, -0.6, -0.8]), 0.45)
    rig = RigCalibration(reference=SIDE, world_from_camera={SIDE: table_from_camera(plane), FRONT: table_from_camera(plane)},
                         table_plane={SIDE: plane, FRONT: plane}, time_offset_s={SIDE: 0.0, FRONT: 0.0},
                         reports={FRONT: {"grade": "poor"}}, unlinked=[FRONT])
    keep_one_camera(rig, {FRONT: seen(6), SIDE: seen(6)})
    assert rig.reference == SIDE and rig.reports[FRONT]["kept"] == {"camera": SIDE, "why": "reference",
                                                                     "hand_seconds": {SIDE: 0.2, FRONT: 0.2}}
    # Two cameras that are related are left as they are.
    related = RigCalibration(reference=FRONT, world_from_camera=dict(rig.world_from_camera), table_plane=rig.table_plane,
                             reports={SIDE: {"grade": "good"}})
    keep_one_camera(related, {FRONT: seen(1), SIDE: seen(9)})
    assert related.reference == FRONT and related.reports == {SIDE: {"grade": "good"}}

    # A relation that was worked out but graded poor is kept unchanged when the other camera becomes the reference:
    # where each camera is relative to the other, and how far apart their clocks are.
    plane_side = Plane(np.array([0.3, -0.5, -0.81]) / np.linalg.norm([0.3, -0.5, -0.81]), 0.46)
    turned = np.radians(120.0)
    side_pose = Rigid(np.array([[np.cos(turned), -np.sin(turned), 0.0], [np.sin(turned), np.cos(turned), 0.0], [0.0, 0.0, 1.0]]),
                      np.array([0.88, 0.56, 0.46]))
    poor =RigCalibration(reference=FRONT, world_from_camera={FRONT: table_from_camera(plane), SIDE: side_pose},
                          table_plane={FRONT: plane, SIDE: plane_side}, time_offset_s={FRONT: 0.0, SIDE: -0.05},
                          reports={SIDE: {"grade": "poor"}}, unlinked=[SIDE])
    before = poor.world_from_camera[SIDE].inverse().compose(poor.world_from_camera[FRONT])
    keep_one_camera(poor, {FRONT: seen(2), SIDE: seen(8)})
    assert poor.reference == SIDE and poor.unlinked == [FRONT] and poor.time_offset_s == {SIDE: 0.0, FRONT: pytest.approx(0.05)}
    after = poor.world_from_camera[SIDE].inverse().compose(poor.world_from_camera[FRONT])
    assert after.angle_to(before) < 1e-9 and after.t == pytest.approx(before.t, abs=1e-12)
    own = table_from_camera(plane_side)
    assert poor.world_from_camera[SIDE].R == pytest.approx(own.R) and poor.world_from_camera[SIDE].t == pytest.approx(own.t)


# ---------------------------------------------------------------------------
# Wherever the cameras are, and whichever is the reference
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def layout_rig(layout_recording):
    """The recording of a camera layout (conftest.layout_recording), its noisy detections, and its calibration with
    either camera as the reference, each worked out once."""
    detections, rigs = {}, {}

    def calibrated(layout: str, reference: str):
        truth = layout_recording(layout)
        recording = open_recording(truth.folder)
        if layout not in detections:
            detections[layout] = {serial: detect(truth, serial, pixel_noise=PIXEL_NOISE, disagreement_px=PIXEL_NOISE, seed=n)
                                  for n, serial in enumerate(recording.cameras)}
        if (layout, reference) not in rigs:
            rigs[layout, reference] = calibrate_rig(recording.cameras, detections[layout], clock_shared=recording.clock_shared,
                                                    reference=reference)
        return truth, recording, detections[layout], rigs[layout, reference]
    return calibrated


@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_the_cameras_are_related_wherever_they_stand(layout_rig, layout):
    truth, recording, detections, rig = layout_rig(layout, FRONT)
    assert rig.unlinked == [] and rig.reports[SIDE]["grade"] == "good"
    angle, distance = pose_error(rig, truth, SIDE)
    assert distance < POSITION_TOLERANCE_M and angle < ANGLE_TOLERANCE_DEG


@pytest.mark.parametrize("layout", ["demo", "near overhead"])
def test_choosing_the_other_camera_as_the_reference_leaves_what_does_not_depend_on_the_frame_as_it_was(layout_rig, layout):
    truth, recording, detections, by_front = layout_rig(layout, FRONT)
    *_, by_side = layout_rig(layout, SIDE)
    assert by_side.reference == SIDE and by_side.unlinked == [] and by_side.reports[FRONT]["grade"] == "good"
    # The world frame is the reference's table frame, wherever that camera is, even looking nearly straight down.
    true_side = truth.rig(SIDE).world_from_camera[SIDE]
    assert by_side.world_from_camera[SIDE].angle_to(true_side) < 0.02 and np.linalg.norm(by_side.world_from_camera[SIDE].t - true_side.t) < 0.0002
    # The two cameras are related to each other the same way, and their clocks the same way around. The fit is not
    # symmetric in the two cameras (docs/tests.md), so the relations differ within the fit's own repeatability.
    relation = [rig.world_from_camera[FRONT].inverse().compose(rig.world_from_camera[SIDE]) for rig in (by_front, by_side)]
    assert relation[0].angle_to(relation[1]) < 0.1 and np.linalg.norm(relation[0].t - relation[1].t) < 0.002
    assert by_side.time_offset_s[FRONT] == pytest.approx(-by_front.time_offset_s[SIDE], abs=0.002)
    # The hand: its size, its height above the table, how far the wrist traveled and how far off it is.
    found = {}
    for reference, rig in ((FRONT, by_front), (SIDE, by_side)):
        skeleton = build_skeleton(recording.cameras, detections, rig)
        (hand,) = skeleton.hands
        to_world = rig.world_from_camera[reference].compose(truth.cameras[reference].world_from_color.inverse())
        true = to_world.apply(truth.hands[0].joints(truth.scene_time(reference, skeleton.time)).reshape(-1, 3)).reshape(hand.xyz.shape)
        wrist = hand.xyz[np.isfinite(hand.xyz[:, 0]).all(axis=1), 0]
        found[reference] = {"size": skeleton.hand_size_m, "height": float(np.median(wrist[:, 2])),
                            "path": float(np.linalg.norm(np.diff(wrist, axis=0), axis=1).sum()),
                            "error": float(np.nanmedian(np.linalg.norm(hand.xyz - true, axis=-1)))}
    front, side = found[FRONT], found[SIDE]
    assert side["size"] == pytest.approx(front["size"], abs=0.001) and side["height"] == pytest.approx(front["height"], abs=0.001)
    assert side["path"] == pytest.approx(front["path"], rel=0.01)
    assert max(front["error"], side["error"]) < 0.003 and abs(front["error"] - side["error"]) < 0.0005


# ---------------------------------------------------------------------------
# The parts
# ---------------------------------------------------------------------------


def test_the_table_frame_has_the_camera_above_its_origin_looking_along_x(scene):
    truth, recording, detections = scene
    planes = truth.rig().table_plane
    # The front camera's table frame is the world frame of the synthetic scene.
    found, true = table_from_camera(planes[FRONT]), truth.cameras[FRONT].world_from_color
    assert found.R == pytest.approx(true.R, abs=1e-9) and found.t == pytest.approx(true.t, abs=1e-9)

    side = truth.cameras[SIDE].color
    frame = table_from_camera(planes[SIDE])
    assert frame.R @ frame.R.T == pytest.approx(np.eye(3), abs=1e-12)
    assert np.linalg.det(frame.R) == pytest.approx(1.0)
    assert frame.apply(np.zeros(3)) == pytest.approx([0.0, 0.0, side.t[2]])
    forward = frame.rotate(np.array([0.0, 0.0, 1.0]))
    assert forward[0] > 0 and forward[1] == pytest.approx(0.0, abs=1e-12)
    # Points of the table, expressed in the camera's frame, come out at height zero.
    on_table = np.array([[0.5, 0.0, 0.0], [0.3, -0.2, 0.0], [0.9, 0.4, 0.0]])
    assert frame.apply(side.from_world(on_table))[:, 2] == pytest.approx(0.0, abs=1e-12)


def test_a_camera_looking_straight_down_still_gets_a_table_frame():
    frame = table_from_camera(Plane(np.array([0.0, 0.0, -1.0]), 0.6))
    assert np.linalg.det(frame.R) == pytest.approx(1.0)
    assert frame.apply(np.zeros(3)) == pytest.approx([0.0, 0.0, 0.6])
    assert frame.apply(np.array([0.1, -0.2, 0.6]))[2] == pytest.approx(0.0)


def test_interpolation_is_linear_and_refuses_gaps_and_ends():
    source = np.array([0.0, 1.0, 2.0, 4.0, 5.0])
    values = np.array([[0.0, 100.0], [10.0, 110.0], [20.0, 120.0], [40.0, 140.0], [50.0, 150.0]])
    at = np.array([-0.5, 0.5, 1.0, 1.75, 3.0, 4.5, 5.0, 5.5])
    out = interpolate_to(at, source, values, max_gap_s=1.5)
    assert out[[1, 2, 3, 5, 6]] == pytest.approx(np.array([[5.0, 105.0], [10.0, 110.0], [17.5, 117.5], [45.0, 145.0], [50.0, 150.0]]))
    # Before the first sample, across the two-second gap, after the last sample.
    assert np.isnan(out[[0, 4, 7]]).all()
    # A missing source sample spoils only the stretches on either side of it.
    values[1] = np.nan
    out = interpolate_to(np.array([0.5, 1.5, 4.5]), source, values, max_gap_s=1.5)
    assert np.isnan(out[:2]).all() and out[2] == pytest.approx([45.0, 145.0])


def a_hand(at=(100.0, 100.0)) -> np.ndarray:
    """Keypoints (21, 2) of a hand 50 pixels long, in pixels."""
    spread = np.array([[x, y] for x in np.linspace(0.0, 100.0, 7) for y in (0.0, 20.0, 40.0)])
    spread[9] = spread[0] + [50.0, 0.0]  # wrist to middle knuckle, the measure of the hand's size
    return spread + at


def detections_of(frames: list[dict], fps: float = 60.0) -> Detections2D:
    """Detections of a few frames ``fps`` a second, each given as {model: [hand keypoints, ...]}."""
    models = ("mediapipe", "rtmpose")
    keypoints = {m: np.full((len(frames), MAX_HANDS, 21, 2), np.nan, np.float32) for m in models}
    for k, frame in enumerate(frames):
        for model, hands in frame.items():
            for slot, hand in enumerate(hands):
                keypoints[model][k, slot] = hand
    return Detections2D(time=np.arange(len(frames)) / fps, frame=np.arange(len(frames)), keypoints=keypoints,
                        scores={m: np.zeros((len(frames), MAX_HANDS, 21), np.float32) for m in models},
                        handedness={m: np.zeros((len(frames), MAX_HANDS), np.float32) for m in models},
                        unreadable=np.zeros(len(frames), bool))


def test_only_frames_with_one_hand_are_used_and_joints_are_weighed_by_agreement():
    hand = a_hand()
    off_by_a_little, off_on_one_joint = hand + 2.0, hand.copy()
    off_on_one_joint[8] += [0.0, 15.0]  # 30% of the hand's length
    keypoints, weights = one_hand_keypoints(detections_of([
        {},
        {"mediapipe": [hand]},
        {"mediapipe": [hand], "rtmpose": [off_by_a_little]},
        {"mediapipe": [hand], "rtmpose": [off_on_one_joint]},
        {"mediapipe": [hand, a_hand(at=(400.0, 300.0))]},
        {"mediapipe": [hand], "rtmpose": [a_hand(at=(400.0, 300.0))]},
    ]))
    # No hand: nothing.
    assert np.isnan(keypoints[0]).all() and (weights[0] == 0).all()
    # One model only: its answer, at half weight.
    assert keypoints[1] == pytest.approx(hand) and (weights[1] == 0.5).all()
    # Two models that agree: their mean, at full weight.
    assert keypoints[2] == pytest.approx(hand + 1.0) and (weights[2] == 1.0).all()
    # Two models that part ways on one joint: that joint is dropped, the others count.
    assert weights[3, 8] == 0.0 and (np.delete(weights[3], 8) == 1.0).all()
    # Two hands in view, whichever model reports them: the frame is not used.
    assert (weights[4] == 0).all() and (weights[5] == 0).all()
    assert np.isnan(keypoints[4]).all() and np.isnan(keypoints[5]).all()


def moving(frames: int, step_px: float = 4.0) -> list[np.ndarray]:
    """A hand that goes back and forth over 120 pixels (more than two of its palm lengths)."""
    return [a_hand(at=(100.0 + abs((k * step_px) % 240.0 - 120.0), 100.0)) for k in range(frames)]


def test_with_a_second_hand_resting_in_view_the_hand_that_moves_is_used():
    resting = a_hand(at=(400.0, 300.0))
    path = moving(90)
    keypoints, weights = one_hand_keypoints(detections_of([{"mediapipe": [resting, hand], "rtmpose": [hand + 1.0]} for hand in path]))
    assert keypoints == pytest.approx(np.array(path) + 0.5)
    assert (weights == 1.0).all()


def test_the_hand_that_moves_is_followed_however_many_frames_are_skipped():
    # 12 palm lengths a second (about 1 m/s): a fifth of a palm length per frame at
    # 60 frames a second, more than a palm length from one analyzed frame to the
    # next when only every sixth frame is analyzed.
    resting = a_hand(at=(600.0, 500.0))
    path = moving(180, step_px=10.0)
    frames = [{"mediapipe": [resting, hand], "rtmpose": [hand + 1.0]} for hand in path]
    for stride in (1, 6):
        keypoints, weights = one_hand_keypoints(detections_of(frames[::stride], fps=60.0 / stride))
        assert (weights == 1.0).all()
        assert keypoints == pytest.approx(np.array(path[::stride]) + 0.5)


def test_a_resting_hand_seen_alone_is_not_taken_for_the_hand_that_does_the_test():
    resting = a_hand(at=(400.0, 300.0))
    path = moving(90)
    # For twenty frames the detector misses the moving hand and sees only the resting one.
    frames = [{"mediapipe": [resting] if 30 <= k < 50 else [resting, hand]} for k, hand in enumerate(path)]
    keypoints, weights = one_hand_keypoints(detections_of(frames))
    assert (weights[30:50] == 0).all() and np.isnan(keypoints[30:50]).all()
    assert (weights[:30] == 0.5).all() and keypoints[5] == pytest.approx(path[5])


def test_two_hands_that_both_move_leave_it_open_which_one_to_use():
    left, right = moving(90), [hand + [0.0, 250.0] for hand in moving(90, step_px=5.0)]
    _, weights = one_hand_keypoints(detections_of([{"mediapipe": [a, b]} for a, b in zip(left, right)]))
    assert (weights == 0).all()


def test_two_hands_that_come_close_are_not_followed_as_one():
    # A hand sweeps across the picture and back, over the place of another hand that
    # rests. While the two are within reach of each other it is not plain which is
    # which, and nothing is used; before and after, the moving hand is.
    resting = a_hand(at=(300.0, 100.0))
    path = [a_hand(at=(100.0 + abs((8.0 * k) % 800.0 - 400.0), 100.0)) for k in range(100)]
    keypoints, weights = one_hand_keypoints(detections_of([{"mediapipe": [resting, hand]} for hand in path]))
    used = weights.any(axis=1)
    apart = np.array([abs(hand[0, 0] - resting[0, 0]) for hand in path])
    # (Within a few pixels the two made-up hands are one and the same picture, as no two real hands are.)
    distinct = apart >= 8.0
    assert not used[distinct & (apart < 30.0)].any()  # too close together to distinguish
    assert used[apart > 60.0].mean() > 0.8
    for k in np.nonzero(used & distinct)[0]:
        assert keypoints[k] == pytest.approx(path[k])  # never the resting hand


def test_a_joint_the_models_place_further_apart_than_the_tolerance_is_dropped():
    hand = a_hand()
    apart = hand.copy()
    apart[8] += [0.0, 8.0]  # 16% of the hand's length, where 12% is allowed
    _, weights = one_hand_keypoints(detections_of([{"mediapipe": [hand], "rtmpose": [apart]}]))
    assert weights[0, 8] == 0.0


def test_grades_follow_hold_out_error_repeatability_and_amount_of_data():
    good = {"reprojection_px": 1.0, "held_out_reprojection_px": 1.5, "split_angle_deg": 0.3, "split_shift_mm": 3.0, "frames": 300}
    assert grade(good) == "good"
    assert grade({**good, "held_out_reprojection_px": 4.0}) == "fair"
    assert grade({**good, "split_angle_deg": 2.0}) == "fair"
    assert grade({**good, "split_shift_mm": 20.0}) == "fair"
    assert grade({**good, "frames": 60}) == "fair"
    assert grade({**good, "held_out_reprojection_px": 8.0}) == "poor"
    assert grade({**good, "split_angle_deg": 5.0}) == "poor"
    assert grade({**good, "frames": 25}) == "poor"
    # Without a hold-out check the best that can be said is "fair", however small the error of the fit itself.
    unchecked = {"reprojection_px": 0.5, "held_out_reprojection_px": None, "split_angle_deg": None, "split_shift_mm": None, "frames": 300}
    assert grade(unchecked) == "fair"
    assert grade({**unchecked, "reprojection_px": 7.0}) == "poor"
    # An error too large to compute (most points behind a camera) fails, whether it is infinite or already stored as None.
    assert grade({**good, "held_out_reprojection_px": np.inf}) == "poor"
    assert grade({**unchecked, "reprojection_px": None}) == "poor"


def test_the_part_of_the_table_the_hand_covered_is_measured_along_its_own_directions():
    # Points spread evenly over a strip 40 by 10 cm, lying along the table frame's axes and turned 45 degrees: the
    # figures do not depend on which way the reference camera looks.
    rng = np.random.default_rng(1)
    strip = rng.uniform([-0.2, -0.05], [0.2, 0.05], size=(20000, 2))
    turned = strip @ np.array([[np.cos(np.pi / 4), np.sin(np.pi / 4)], [-np.sin(np.pi / 4), np.cos(np.pi / 4)]]) + [0.6, -0.1]
    # Between the 2nd and 98th percentiles: 96% of the length and of the width.
    for points in (strip, turned):
        assert calibrate._extent_cm(points) == pytest.approx([38.4, 9.6], abs=0.3)
    assert calibrate._extent_cm(np.vstack([turned, [[np.nan, np.nan]]])) == pytest.approx([38.4, 9.6], abs=0.3)
    assert all(np.isnan(calibrate._extent_cm(np.full((3, 2), np.nan))))


def test_a_first_relation_needs_more_palm_joints_to_agree_than_two_frames_hold():
    camera = Intrinsics(width=848, height=480, fx=606.0, fy=606.0, cx=424.0, cy=240.0)
    turn = calibrate._planar(0.3, 0.1, -0.05)  # from the first camera's table frame to the second's
    rng = np.random.default_rng(0)

    def problem(frames: int) -> calibrate._PairProblem:
        # Joints spread over the table, seen with exact depth by two cameras whose table frames are their own frames.
        in_a = np.column_stack([rng.uniform(-0.2, 0.2, (21 * frames, 2)), rng.uniform(0.6, 0.9, 21 * frames)])
        in_b = turn.apply(in_a)
        return calibrate._PairProblem(camera, camera, Rigid(), Rigid(), camera.project(in_a), camera.project(in_b),
                                      np.ones(21 * frames), in_a[:, 2], in_b[:, 2], np.zeros(21 * frames, dtype=int))

    assert problem(2).initial_guess() is None
    assert problem(3).initial_guess() == pytest.approx([0.3, 0.1, -0.05], abs=1e-9)


def test_a_rig_calibration_survives_saving_and_loading(tmp_path, scene):
    truth, recording, detections = scene
    rig = truth.rig()
    rig.time_offset_s[SIDE] = -0.0123
    rig.reports[SIDE] = {"grade": "fair", "frames": 77}
    rig.unreadable_depth = {SIDE: [7, 40]}
    rig.save(tmp_path / "calibration.json")
    loaded = RigCalibration.load(tmp_path / "calibration.json")
    assert loaded.reference == FRONT and loaded.grade == "fair" and loaded.linked == [FRONT, SIDE]
    assert loaded.time_offset_s == rig.time_offset_s and loaded.reports == rig.reports
    assert loaded.unreadable_depth == {SIDE: [7, 40]}
    for serial in (FRONT, SIDE):
        assert loaded.world_from_camera[serial].R == pytest.approx(rig.world_from_camera[serial].R, abs=1e-15)
        assert loaded.world_from_camera[serial].t == pytest.approx(rig.world_from_camera[serial].t, abs=1e-15)
        assert loaded.table_plane[serial].normal == pytest.approx(rig.table_plane[serial].normal, abs=1e-15)
        assert loaded.table_plane[serial].d == rig.table_plane[serial].d
    assert not (tmp_path / "calibration.json.tmp").exists()


def test_a_value_that_is_not_a_number_is_refused_when_saving(tmp_path, scene):
    # It must fail in the step that produced it, not when a later step reads the file.
    rig = scene[0].rig()
    rig.reports[SIDE] = {"grade": "fair", "frames": 77, "reprojection_px": float("nan")}
    with pytest.raises(ValueError):
        rig.save(tmp_path / "calibration.json")


def test_a_relation_that_puts_the_hand_behind_a_camera_does_not_fit(scene):
    truth, recording, detections = scene
    planes = truth.rig().table_plane
    side_from_front = truth.cameras[SIDE].world_from_color.inverse().compose(truth.cameras[FRONT].world_from_color)

    def misfit(relation: Rigid) -> tuple[float, int]:
        return check_relation(recording.cameras[FRONT], recording.cameras[SIDE], detections[FRONT], detections[SIDE],
                              planes[FRONT], planes[SIDE], relation)

    assert misfit(side_from_front)[0] < 1.0
    # The side camera turned around to face away from the table.
    error, frames = misfit(Rigid(np.diag([-1.0, 1.0, -1.0])).compose(side_from_front))
    assert error > FAIR["reprojection_px"] and frames >= 100


def test_the_overall_grade_is_the_worst_pair_and_single_without_a_second_camera():
    frame, plane = Rigid(), Plane(np.array([0.0, -1.0, 0.0]), 0.45)
    def rig(reports: dict, unlinked: list) -> RigCalibration:
        serials = ["a", *reports]
        return RigCalibration("a", {s: frame for s in serials}, {s: plane for s in serials}, reports=reports, unlinked=unlinked)

    assert rig({}, []).grade == "single"
    assert rig({"b": {"grade": "good"}}, []).grade == "good"
    assert rig({"b": {"grade": "good"}, "c": {"grade": "fair"}}, []).grade == "fair"
    assert rig({"b": {"grade": "poor"}}, ["b"]).grade == "single"
    assert rig({"b": {"grade": "poor"}, "c": {"grade": "good"}}, ["b"]).grade == "good"
