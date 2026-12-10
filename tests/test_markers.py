"""The optional marker board: the printed layout, finding it in an image, relating two cameras."""

import cv2
import numpy as np
import pytest

from synthetic import FRONT, NO_QUIRKS, SIDE, WORK_CENTER, detect, write_recording
from ue_assess.geometry.calibrate import calibrate_rig
from ue_assess.geometry.camera import Intrinsics, Rigid
from ue_assess.geometry.markers import (
    CAPTION_MM, GAP_M, MARKER_M, MIN_PAIRS, PAGE_MARGIN_MM, _squares_mm, board_grade, board_size_mm, board_svg, find_board,
    relate_cameras_by_board,
)
from ue_assess.io.recording import open_recording

CAMERA = Intrinsics(width=848, height=480, fx=606.0, fy=606.0, cx=424.0, cy=240.0)
PIXELS_PER_MM = 8.0


def board_image(pixels_per_mm: float) -> np.ndarray:
    """The board as a gray-scale picture, laid out as the printed board is (``board_svg``)."""
    width, height = board_size_mm()
    image = np.full((int(round(height * pixels_per_mm)), int(round(width * pixels_per_mm))), 255, dtype=np.uint8)
    for left, top, side, white in _squares_mm():
        x0, y0 = int(round(left * pixels_per_mm)), int(round(top * pixels_per_mm))
        x1, y1 = int(round((left + side) * pixels_per_mm)), int(round((top + side) * pixels_per_mm))
        image[y0:y1, x0:x1] = 255 if white else 0
    return image


def looking_at(eye: np.ndarray, target: np.ndarray) -> Rigid:
    """Pose (camera from board) of a camera at ``eye`` looking at ``target``, both in board coordinates."""
    forward = (target - eye) / np.linalg.norm(target - eye)
    right = np.cross(forward, [0.0, 0.0, -1.0])
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)
    R = np.stack([right, down, forward])
    return Rigid(R, -R @ eye)


def photograph(camera_from_board: Rigid, noise: float = 2.0, seed: int = 0, camera: Intrinsics = CAMERA) -> np.ndarray:
    """What a camera at the given pose sees of the printed board lying on a gray table."""
    page = board_image(PIXELS_PER_MM)
    # Page pixel -> board meters: the board's origin is the top-left corner of
    # marker 0, one page margin in from the page's corner.
    to_board = np.array([[1e-3 / PIXELS_PER_MM, 0.0, -PAGE_MARGIN_MM * 1e-3], [0.0, 1e-3 / PIXELS_PER_MM, -PAGE_MARGIN_MM * 1e-3], [0.0, 0.0, 1.0]])
    R, t = camera_from_board.R, camera_from_board.t
    K = np.array([[camera.fx, 0.0, camera.cx], [0.0, camera.fy, camera.cy], [0.0, 0.0, 1.0]])
    board_to_image = K @ np.column_stack([R[:, 0], R[:, 1], t])
    image = cv2.warpPerspective(page, board_to_image @ to_board, (camera.width, camera.height), flags=cv2.INTER_AREA, borderValue=150)
    image = cv2.GaussianBlur(image, (0, 0), 0.7).astype(float)
    image += np.random.default_rng(seed).normal(0.0, noise, image.shape)
    return cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)


BOARD_CENTER = np.array([1.5 * MARKER_M + GAP_M, 2.0 * MARKER_M + 1.5 * GAP_M, 0.0])


def test_the_printed_layout_is_the_board_the_detector_expects():
    # A close, clean view: every marker must be found, and the fit of the corners
    # to the board's own geometry must be near perfect. A layout that numbered the
    # markers differently or mirrored them would fail one or the other. (The view is
    # tilted because a flat target seen from straight above has two poses that
    # fit, which find_board refuses to choose between.)
    pose = looking_at(BOARD_CENTER + [0.0, 0.22, -0.42], BOARD_CENTER)
    seen = find_board(photograph(pose, noise=0.0), CAMERA)
    assert seen is not None and seen.markers == 12
    assert seen.fit_px < 0.3
    assert np.linalg.norm(seen.camera_from_board.t - pose.t) < 0.001
    assert seen.camera_from_board.angle_to(pose) < 0.2


@pytest.mark.parametrize("eye", [(-0.25, 0.55, -0.45), (0.65, 0.40, -0.46), (0.10, -0.50, -0.45)])
def test_the_board_is_located_from_an_oblique_view(eye):
    pose = looking_at(BOARD_CENTER + np.array(eye), BOARD_CENTER)
    seen = find_board(photograph(pose), CAMERA)
    assert seen is not None and seen.markers >= 8
    # Position of the camera relative to the board, and its orientation.
    assert np.linalg.norm(seen.camera_from_board.inverse().t - pose.inverse().t) < 0.002
    assert seen.camera_from_board.angle_to(pose) < 0.2


def test_two_cameras_are_related_through_the_board():
    front = looking_at(BOARD_CENTER + [-0.25, 0.55, -0.45], BOARD_CENTER)
    side = looking_at(BOARD_CENTER + [0.65, 0.40, -0.46], BOARD_CENTER)
    seen_front, seen_side = find_board(photograph(front, seed=1), CAMERA), find_board(photograph(side, seed=2), CAMERA)
    found = seen_side.camera_from_board.compose(seen_front.camera_from_board.inverse())
    truth = side.compose(front.inverse())
    assert np.linalg.norm(found.t - truth.t) < 0.002
    assert found.angle_to(truth) < 0.2


def test_a_board_on_the_table_relates_the_two_cameras_of_a_recording(tmp_path):
    # A recording of an empty table on which the board lies face up for its whole
    # length: the color frames are replaced by what each camera would see of it.
    truth = write_recording(tmp_path / "rec", frames=90, quirks=NO_QUIRKS)
    recording = open_recording(truth.folder)
    face_up = Rigid(np.diag([1.0, -1.0, -1.0]), np.array([WORK_CENTER[0] - 0.09, WORK_CENTER[1] + 0.12, 0.0]))  # world from board
    for seed, (serial, camera) in enumerate(recording.cameras.items()):
        camera_from_board = truth.cameras[serial].world_from_color.inverse().compose(face_up)
        for i in range(camera.n_color):
            picture = photograph(camera_from_board, seed=100 * seed + i, camera=camera.calibration.color)
            cv2.imwrite(str(camera.color_path(i)), picture, [cv2.IMWRITE_JPEG_QUALITY, 92])

    found, report = relate_cameras_by_board(recording.cameras[FRONT], recording.cameras[SIDE], every_s=0.1)
    truly = truth.cameras[SIDE].world_from_color.inverse().compose(truth.cameras[FRONT].world_from_color)
    assert np.linalg.norm(found.t - truly.t) < 0.003 and found.angle_to(truly) < 0.2
    assert report["grade"] == "good" and report["frames"] >= 5 and report["markers_seen"] >= 8

    # The rig calibration prefers the board and keeps nothing it could not check.
    no_hands = {serial: detect(truth, serial) for serial in recording.cameras}
    rig = calibrate_rig(recording.cameras, no_hands, reference=FRONT)
    assert rig.unlinked == [] and rig.reports[SIDE]["method"] == "printed marker board"
    assert np.linalg.norm(rig.world_from_camera[SIDE].t - truth.cameras[SIDE].world_from_color.t) < 0.004

    # A color file cut off part-way, or empty, leaves its moment out; it does not stop the check.
    front_file = recording.cameras[FRONT].color_path(0)
    front_file.write_bytes(front_file.read_bytes()[: 2 * front_file.stat().st_size // 3])
    for i in range(1, recording.cameras[SIDE].n_color, 3):
        recording.cameras[SIDE].color_path(i).write_bytes(b"")
    found, fewer = relate_cameras_by_board(recording.cameras[FRONT], recording.cameras[SIDE], every_s=0.1)
    assert np.linalg.norm(found.t - truly.t) < 0.003 and found.angle_to(truly) < 0.2
    assert fewer["grade"] == "good" and MIN_PAIRS <= fewer["frames"] < report["frames"]


def test_a_misprinted_scale_is_corrected_by_the_measured_check_line():
    pose = looking_at(BOARD_CENTER + [0.0, 0.3, -0.5], BOARD_CENTER)
    image = photograph(pose)
    # Told that the 100 mm line measures 97 mm, every distance shrinks by 3 percent.
    as_printed, shrunk = find_board(image, CAMERA), find_board(image, CAMERA, scale=0.97)
    assert np.linalg.norm(shrunk.camera_from_board.t) == pytest.approx(0.97 * np.linalg.norm(as_printed.camera_from_board.t), rel=1e-3)


def test_a_board_relation_is_graded_by_what_a_straying_sighting_does_to_a_point_at_the_working_distance():
    # As much as the hand calibration's reprojection limit for the same grade: 3 px
    # (4 mm, 0.3 degrees) for good, 6 px (8 mm, 0.6 degrees) for fair.
    assert board_grade(fit_px=0.3, spread_mm=3.5, spread_deg=0.25) == "good"
    assert board_grade(fit_px=0.3, spread_mm=4.5, spread_deg=0.25) == "fair"
    assert board_grade(fit_px=0.3, spread_mm=3.5, spread_deg=0.5) == "fair"
    assert board_grade(fit_px=0.7, spread_mm=3.5, spread_deg=0.25) == "fair"
    assert board_grade(fit_px=0.3, spread_mm=8.5, spread_deg=0.25) == "poor"
    assert board_grade(fit_px=0.3, spread_mm=3.5, spread_deg=0.8) == "poor"
    assert board_grade(fit_px=1.2, spread_mm=1.0, spread_deg=0.1) == "poor"


def test_no_board_in_view_is_reported_as_none():
    blank = np.full((CAMERA.height, CAMERA.width, 3), 150, dtype=np.uint8)
    assert find_board(blank, CAMERA) is None


def test_the_printable_file_has_the_true_size_and_a_check_line():
    svg = board_svg()
    width, height = board_size_mm()
    assert f'width="{width:g}mm"' in svg and "100 mm" in svg
    # Fits both A4 (210 x 297 mm) and US Letter (215.9 x 279.4 mm).
    assert width <= 200 and height + CAPTION_MM <= 266
    assert svg.count("<rect") > 12
