"""Camera model checks against hand-computed values and round trips."""

import json

import numpy as np
import pytest

from synthetic import NO_QUIRKS, SIDE, write_recording
from ue_assess.geometry.camera import CameraCalibration, Intrinsics, Rigid
from ue_assess.io.recording import RecordingError, open_recording

PINHOLE = Intrinsics(width=848, height=480, fx=600.0, fy=610.0, cx=420.0, cy=250.0)
# Coefficients of the size found on a D455 color stream, large enough to matter.
DISTORTED = dict(width=848, height=480, fx=600.0, fy=610.0, ppx=420.0, ppy=250.0, coeffs=[-0.055, 0.065, -0.0008, 0.0005, -0.021])


def test_pinhole_projection_matches_hand_calculation():
    uv = PINHOLE.project(np.array([0.1, -0.05, 0.5]))
    assert uv == pytest.approx([600 * 0.2 + 420, 610 * -0.1 + 250])


def test_points_behind_the_camera_are_not_projected():
    assert np.isnan(PINHOLE.project(np.array([0.1, 0.1, -1.0]))).all()
    assert np.isnan(PINHOLE.project(np.array([0.1, 0.1, 0.0]))).all()


@pytest.mark.parametrize("model", ["distortion.brown_conrady", "distortion.inverse_brown_conrady", "distortion.modified_brown_conrady"])
def test_project_and_deproject_are_inverse_with_distortion(model):
    intr = Intrinsics.from_dict({**DISTORTED, "model": model})
    rng = np.random.default_rng(1)
    points = np.column_stack([rng.uniform(-0.4, 0.4, 500), rng.uniform(-0.25, 0.25, 500), rng.uniform(0.4, 1.5, 500)])
    pixels = intr.project(points)
    back = intr.deproject(pixels, points[:, 2])
    # The SDK's ten fixed-point rounds leave an error far below depth noise.
    assert np.abs(back - points).max() < 1e-5


def test_inverse_brown_conrady_matches_librealsense_formula():
    # Worked by hand from rs2_project_point_to_pixel for one point.
    intr = Intrinsics.from_dict({**DISTORTED, "model": "distortion.inverse_brown_conrady"})
    k1, k2, p1, p2, k3 = DISTORTED["coeffs"]
    x, y = 0.3, -0.2
    r2 = x * x + y * y
    f = 1 + k1 * r2 + k2 * r2**2 + k3 * r2**3
    xs, ys = x * f, y * f
    dx = xs + 2 * p1 * xs * ys + p2 * (r2 + 2 * xs * xs)
    dy = ys + 2 * p2 * xs * ys + p1 * (r2 + 2 * ys * ys)
    assert intr.project(np.array([x, y, 1.0])) == pytest.approx([dx * 600 + 420, dy * 610 + 250])


def test_zero_coefficients_mean_plain_pinhole():
    intr = Intrinsics.from_dict({**DISTORTED, "coeffs": [0, 0, 0, 0, 0], "model": "distortion.inverse_brown_conrady"})
    assert intr.model == "none"
    # Whatever the model: with nothing to apply, even one this package does not implement is the plain pinhole.
    assert Intrinsics.from_dict({**DISTORTED, "coeffs": [0, 0, 0, 0, 0], "model": "distortion.kannala_brandt4"}).model == "none"


@pytest.mark.parametrize("written, meant", [
    # rs2_distortion_to_string and rs-enumerate-devices, and the C API's enumeration names.
    ("Brown Conrady", "distortion.brown_conrady"),
    ("RS2_DISTORTION_BROWN_CONRADY", "distortion.brown_conrady"),
    ("Inverse Brown Conrady", "distortion.inverse_brown_conrady"),
    ("RS2_DISTORTION_INVERSE_BROWN_CONRADY", "distortion.inverse_brown_conrady"),
    ("Modified Brown Conrady", "distortion.modified_brown_conrady"),
    ("brown_conrady", "distortion.brown_conrady"),
])
def test_every_librealsense_spelling_of_a_model_is_read_as_that_model(written, meant):
    point = np.array([0.3, 0.15, 0.6])
    as_written = Intrinsics.from_dict({**DISTORTED, "model": written})
    assert as_written.project(point) == pytest.approx(Intrinsics.from_dict({**DISTORTED, "model": meant}).project(point))
    assert as_written.model != "none"


@pytest.mark.parametrize("model", ["distortion.kannala_brandt4", "Ftheta", None])
def test_coefficients_of_a_model_that_is_not_implemented_are_refused_not_ignored(model):
    # Read as no distortion, they would put the corners of the picture several pixels off without a sign of it.
    block = {**DISTORTED, "model": model} if model else DISTORTED
    with pytest.raises(ValueError, match="distortion"):
        Intrinsics.from_dict(block)


def test_a_recording_whose_lens_model_cannot_be_applied_is_not_opened(tmp_path):
    truth = write_recording(tmp_path / "rec", frames=2, scale=0.25, quirks=NO_QUIRKS)
    path = truth.folder / SIDE / "calibration.json"
    calibration = json.loads(path.read_text())
    calibration["color_intrinsics"].update(model="distortion.kannala_brandt4", coeffs=[-0.05, 0.03, -0.01, 0.002, 0.0])
    path.write_text(json.dumps(calibration))
    with pytest.raises(RecordingError, match="kannala_brandt4' is not supported"):
        open_recording(truth.folder)


def test_realsense_rotation_is_read_column_major():
    # A 90 degree turn about z maps x onto y. Stored column-major, the first three
    # numbers are the first COLUMN of R, i.e. the image of the x axis.
    extr = Rigid.from_realsense({"rotation_col_major": [0, 1, 0, -1, 0, 0, 0, 0, 1], "translation_m": [0.1, 0.2, 0.3]})
    assert extr.apply(np.array([1.0, 0.0, 0.0])) == pytest.approx([0.1, 1.2, 0.3])


def test_rigid_inverse_and_compose():
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    a = Rigid(q, rng.normal(size=3))
    p = rng.normal(size=(10, 3))
    assert a.inverse().apply(a.apply(p)) == pytest.approx(p)
    identity = a.compose(a.inverse())
    assert identity.R == pytest.approx(np.eye(3), abs=1e-12) and identity.t == pytest.approx(np.zeros(3), abs=1e-12)
    assert a.angle_to(a) == pytest.approx(0.0, abs=1e-5)


def test_already_aligned_depth_is_read_at_the_color_pixel():
    cal = CameraCalibration.from_dict(
        {
            "serial": "test",
            "depth_scale_m": 0.001,
            "depth_aligned_to_color": True,
            "color_intrinsics": dict(width=64, height=48, fx=58.0, fy=58.0, ppx=31.5, ppy=23.5, coeffs=[0] * 5),
        }
    )
    assert cal.depth == cal.color
    depth = np.full((48, 64), 700, dtype=np.uint16)
    depth[10, 20] = 0  # no reading there
    found = cal.depth_at_color_pixels(depth, np.array([[31.5, 23.5], [20.0, 10.0], [70.0, 10.0]]))
    assert found == pytest.approx([0.7, np.nan, np.nan], nan_ok=True)
