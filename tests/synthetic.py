"""Synthetic two-camera recordings for which the right answer is known.

Testing the reader, the calibration or the 3D reconstruction takes a recording
whose ground truth is known: where each camera is, when each frame was exposed,
and where every joint of the hand was at that instant. Real recordings cannot
provide that, so this module writes artificial ones in the real recorder's on-disk
format (see ``ue_assess.io.recording``), from a scene simple enough to render
exactly:

* a table top filling the view, the plane z = 0 of the world frame;
* two cameras, each with a depth sensor 15 mm beside its color sensor, placed
  as in the demo recordings or in another of the ``LAYOUTS``;
* any number of rigid 21-joint hands, each moving along a smooth path above the
  table.

The world frame is the one the calibration recovers when camera ``FRONT`` is the
reference: its table frame (origin on the table below it, x along its viewing
direction, z up, meters). ``Truth.rig`` returns the calibration with either camera
as the reference.

Depth images are computed by intersecting each pixel's ray with the table and with
the hand. A hand is a ball at each joint, as thick as a finger, so a depth reading
taken at a joint lands on skin a few millimeters in front of the joint center, as
in a real recording. A ``solid`` hand also has flesh along its bones, so it hides
parts of itself from a camera the way a real hand does. The color images are a flat
gray whose level encodes the frame number. No analysis step looks at them, but the
level lets a test check which frame the reader returned.

The irregularities of the real recorder are reproduced and can each be switched off
through ``Quirks``. ``detect`` stands in for the hand detectors: it projects the
known hand into a camera's images and reports it in the detectors' format, with the
defects of real detectors on request.

The projection and ray geometry is reimplemented here instead of imported from
``ue_assess.geometry.camera``, so the ground truth does not depend on the code
under test.
"""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from ue_assess.geometry.calibrate import RigCalibration, table_from_camera
from ue_assess.geometry.camera import Rigid
from ue_assess.geometry.plane import Plane
from ue_assess.pose.extract import MAX_HANDS, Detections2D
from ue_assess.pose.hand_models import BONES, N_KEYPOINTS

# The two cameras' serial numbers. FRONT sorts first, so it is the reference unless a
# test chooses SIDE. The names are only labels: each layout decides where a camera is.
FRONT, SIDE = "900000000001", "900000000002"

# Stream size of the demo recordings (D435 at 848x480).
WIDTH, HEIGHT = 848, 480
# The recorder stores depth in millimeters.
DEPTH_UNIT_M = 0.001
# Distance between the depth sensor and the color sensor of a D435.
DEPTH_TO_COLOR_BASELINE_M = 0.015
# A D435 measures nothing usable beyond a few meters; such pixels are stored as 0.
MAX_DEPTH_M = 4.0
# Wrist to middle knuckle of the adult in the demo recordings, as reconstructed there.
ADULT_HAND_LENGTH_M = 0.07
# Radius of the ball around each joint as a fraction of the hand's length: 8 mm for
# the adult hand, half the thickness of a finger.
BALL_RADIUS_PER_LENGTH = 0.115
# Time stamp of the first frame of the 9HPT demo recording (24 November 2026).
EPOCH_MS = 1795541704933.9478
# What each camera's own clock might read when a recording starts: milliseconds
# since the camera was plugged in, unrelated between cameras.
HARDWARE_CLOCK_MS = {FRONT: 5_400_000.0, SIDE: 912_345.6}
# A camera numbers its frames from the moment it starts streaming, each stream on
# its own, so a recording begins at arbitrary numbers (these are from a demo file).
FIRST_COUNTER = {"color": 126, "depth": 127}

# Where the hand works in the demo recordings: about half a meter in front of camera
# FRONT, a little above the table.
WORK_CENTER = (0.56, 0.02, 0.12)
# An open hand turned so that neither camera sees one of its joints in front of
# another. Found by trying every heading and roll in steps of 15 degrees: in this
# posture each depth reading taken at a joint lands on that joint's own ball, for
# both cameras, everywhere the hand goes around WORK_CENTER.
OPEN = {"bend": 0.25, "heading_deg": 165.0, "roll_deg": 15.0}

# Placeholder for "no surface" while a depth image is being drawn; stored as 0.
_NOTHING = np.iinfo(np.uint16).max
# The quickest lossless PNG setting. The pixels are what matters, not the file size.
_PNG_FAST = [cv2.IMWRITE_PNG_COMPRESSION, 1, cv2.IMWRITE_PNG_FILTER, cv2.IMWRITE_PNG_FILTER_SUB]


@dataclass(frozen=True)
class _CameraDesign:
    position: tuple[float, float, float]  # color sensor, world meters
    heading_deg: float  # direction of view seen from above, counterclockwise from world x
    tilt_deg: float  # how far below the horizontal it looks
    roll_deg: float  # turn about the direction of view; positive lowers the camera's right side
    color: tuple[float, float, float, float]  # fx, fy, ppx, ppy of the color stream at 848x480
    depth: tuple[float, float, float, float]  # the same for the depth stream
    depth_to_color_rotvec: tuple[float, float, float]  # misalignment of the two sensors, radians


# Position, aim and optics of the two cameras as calibrated in the demo recordings,
# rounded. Both were across the table from the patient, FRONT at the patient's
# front-left and SIDE at the front-right, about 0.45 m above the table and 1.03 m
# apart, their directions of view 123 degrees apart seen from above; both are rolled,
# SIDE by more than a quarter of a right angle.
_RIG = {
    FRONT: _CameraDesign((0.0, 0.0, 0.448), 0.0, 37.1, 9.7, (608.4, 607.3, 417.4, 242.7),
                         (427.8, 427.8, 426.8, 238.5), (-0.0009, 0.0016, 0.0033)),
    SIDE: _CameraDesign((0.865, 0.559, 0.460), -123.1, 27.2, -25.6, (604.6, 604.6, 424.3, 257.4),
                        (424.7, 424.7, 423.6, 242.8), (0.0044, 0.0046, -0.0024)),
}


def _side_at(position: tuple[float, float, float], tilt_deg: float, heading_deg: float | None = None) -> _CameraDesign:
    """Camera SIDE, with its own optics, at another position and without roll, looking toward WORK_CENTER unless ``heading_deg`` is set."""
    if heading_deg is None:
        heading_deg = float(np.degrees(np.arctan2(WORK_CENTER[1] - position[1], WORK_CENTER[0] - position[0])))
    design = _RIG[SIDE]
    return _CameraDesign(position, heading_deg, tilt_deg, 0.0, design.color, design.depth, design.depth_to_color_rotvec)


def _around_work(degrees: float, distance_m: float, height_m: float) -> tuple[float, float, float]:
    """A place ``distance_m`` from WORK_CENTER along the table, in direction ``degrees`` from world x, at ``height_m``."""
    angle = np.radians(degrees)
    return (float(WORK_CENTER[0] + distance_m * np.cos(angle)), float(WORK_CENTER[1] + distance_m * np.sin(angle)), height_m)


# Other camera layouts in which both cameras see the moving hand throughout. FRONT
# stays where it was in the demo, so the world frame is the same in all of them;
# SIDE moves. Seen from the working area, FRONT lies at 180 degrees.
LAYOUTS = {
    "demo": _RIG,
    # SIDE beside the working area, looking across it at right angles to FRONT.
    "right angle": {FRONT: _RIG[FRONT], SIDE: _side_at((WORK_CENTER[0], WORK_CENTER[1] + 0.72, 0.46), 32.0, heading_deg=-90.0)},
    # Both on the same side of the table, 40 cm apart: their directions of view are 27 degrees apart.
    "same side": {FRONT: _RIG[FRONT], SIDE: _side_at((0.0, 0.40, 0.45), 37.0)},
    # SIDE 45 degrees around the working area from FRONT.
    "45 degrees": {FRONT: _RIG[FRONT], SIDE: _side_at(_around_work(135.0, 0.62, 0.46), 36.0)},
    # SIDE nearly straight above the working area, looking down at 85 degrees.
    "near overhead": {FRONT: _RIG[FRONT], SIDE: _side_at((WORK_CENTER[0], WORK_CENTER[1] + 0.06, 0.78), 85.0, heading_deg=-90.0)},
}


@dataclass(frozen=True)
class Sensor:
    """One image stream of a camera: a pinhole at a known place in the world.

    ``R`` and ``t`` take sensor coordinates (x right, y down, z forward) to world
    coordinates. Pixel centers sit on integer coordinates.
    """

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    R: np.ndarray
    t: np.ndarray

    def from_world(self, points: np.ndarray) -> np.ndarray:
        return (np.asarray(points, dtype=float) - self.t) @ self.R

    def project(self, points: np.ndarray) -> np.ndarray:
        """Pixels (..., 2) of world points (..., 3)."""
        p = self.from_world(points)
        return np.stack([self.fx * p[..., 0] / p[..., 2] + self.cx, self.fy * p[..., 1] / p[..., 2] + self.cy], axis=-1)

    def rays(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Viewing rays (x, y, 1) of pixels, in sensor coordinates."""
        return np.stack([(u - self.cx) / self.fx, (v - self.cy) / self.fy, np.ones(np.shape(u))], axis=-1)


def _sensors(design: _CameraDesign, scale: float) -> tuple[Sensor, Sensor, np.ndarray, np.ndarray]:
    """Color and depth sensor of one camera, and the rotation and shift from depth to color."""
    heading, tilt, roll = np.radians([design.heading_deg, design.tilt_deg, design.roll_deg])
    forward = np.array([np.cos(tilt) * np.cos(heading), np.cos(tilt) * np.sin(heading), -np.sin(tilt)])
    level_right = np.array([np.sin(heading), -np.cos(heading), 0.0])
    level_down = np.cross(forward, level_right)
    right = np.cos(roll) * level_right + np.sin(roll) * level_down
    down = np.cos(roll) * level_down - np.sin(roll) * level_right
    R_color = np.column_stack([right, down, forward])
    t_color = np.array(design.position)

    rotation, _ = cv2.Rodrigues(np.array(design.depth_to_color_rotvec))
    shift = np.array([DEPTH_TO_COLOR_BASELINE_M, 0.0, 0.0])
    size = (round(WIDTH * scale), round(HEIGHT * scale))
    color = Sensor(*size, *(scale * v for v in design.color), R_color, t_color)
    depth = Sensor(*size, *(scale * v for v in design.depth), R_color @ rotation, R_color @ shift + t_color)
    return color, depth, rotation, shift


def _calibration_json(serial: str, color: Sensor, depth: Sensor, rotation: np.ndarray, shift: np.ndarray) -> dict:
    """The content of a recorder ``calibration.json``."""

    def stream(sensor: Sensor, model: str) -> dict:
        return {"width": sensor.width, "height": sensor.height, "fx": sensor.fx, "fy": sensor.fy,
                "ppx": sensor.cx, "ppy": sensor.cy, "model": model, "coeffs": [0.0] * 5}

    return {
        "serial": serial,
        "depth_scale_m": DEPTH_UNIT_M,
        "depth_aligned_to_color": False,
        "depth_intrinsics": stream(depth, "distortion.brown_conrady"),
        "color_intrinsics": stream(color, "distortion.inverse_brown_conrady"),
        # librealsense lists a rotation column by column.
        "depth_to_color": {"rotation_col_major": rotation.T.ravel().tolist(), "translation_m": shift.tolist()},
    }


# ---------------------------------------------------------------------------
# The hand
# ---------------------------------------------------------------------------

# Each digit: the position of its first joint in the plane of the palm, the direction
# the digit points there (degrees from x toward the thumb side), and the lengths of
# its three segments. Everything is in units of the hand's length (wrist to middle
# knuckle); the proportions are those of an ordinary adult hand.
_THUMB = ((0.28, 0.30), 40.0, (0.42, 0.36, 0.30))
_FINGERS = (
    ((0.97, 0.26), 5.0, (0.55, 0.33, 0.26)),
    ((1.00, 0.00), 0.0, (0.62, 0.38, 0.27)),
    ((0.94, -0.24), -6.0, (0.57, 0.36, 0.27)),
    ((0.83, -0.45), -14.0, (0.44, 0.26, 0.24)),
)
# How far each successive segment folds toward the palm in a loose grasp, degrees.
_THUMB_FOLD_DEG = (15.0, 15.0, 15.0)
_FINGER_FOLD_DEG = (30.0, 40.0, 25.0)


def hand_shape(side: str = "right", length_m: float = ADULT_HAND_LENGTH_M, bend: float = 1.0) -> np.ndarray:
    """Joint centers (21, 3) of a hand in its own frame, meters, in the detectors' order.

    The wrist is at the origin, x runs toward the middle knuckle, z points out of
    the back of the hand, and y points to the thumb side of a right hand. A left
    hand is the mirror image in y. ``bend`` scales how far the fingers fold toward
    the palm: 1 is a loose grasp, 0 a flat hand, a negative value bends them
    backward.
    """
    joints = [np.zeros(3)]
    for (base, direction_deg, segments), folds_deg in ((_THUMB, _THUMB_FOLD_DEG), *((f, _FINGER_FOLD_DEG) for f in _FINGERS)):
        point = np.array([*base, 0.0])
        joints.append(point)
        direction, fold = np.radians(direction_deg), 0.0
        for length, step_deg in zip(segments, folds_deg):
            fold += bend * np.radians(step_deg)
            point = point + length * np.array([np.cos(fold) * np.cos(direction), np.cos(fold) * np.sin(direction), -np.sin(fold)])
            joints.append(point)
    shape = np.array(joints) * length_m
    if side == "left":
        shape[:, 1] *= -1.0
    return shape


def sway(center: tuple[float, float, float], reach: tuple[float, float, float], period_s: float) -> Callable[[np.ndarray], np.ndarray]:
    """A smooth closed path around ``center``: a figure of eight seen from above that also rises and falls."""

    def position(scene_time: np.ndarray) -> np.ndarray:
        phase = 2.0 * np.pi * np.asarray(scene_time, dtype=float)[..., None] / period_s
        return np.asarray(center) + np.asarray(reach) * np.sin(phase * np.array([1.0, 2.0, 3.0]))

    return position


class Hand:
    """A rigid hand whose wrist follows ``wrist_path`` (scene time -> world position).

    With the default angles the palm faces the table and the fingers point back
    along world x, toward camera FRONT. ``heading_deg`` is the direction the fingers
    point seen from above; ``roll_deg`` turns the hand about that direction and,
    when positive, raises the thumb of a right hand.

    The depth sensors see a ball around every joint. A ``solid`` hand has more balls
    along its bones, close enough together to form whole fingers and a palm.
    """

    def __init__(self, side: str, wrist_path: Callable[[np.ndarray], np.ndarray], *, length_m: float = ADULT_HAND_LENGTH_M,
                 bend: float = 1.0, heading_deg: float = 180.0, roll_deg: float = 0.0, solid: bool = False):
        self.side = side
        self.wrist_path = wrist_path
        self.radius_m = BALL_RADIUS_PER_LENGTH * length_m
        heading, roll = np.radians(heading_deg), np.radians(roll_deg)
        about_fingers = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(roll), -np.sin(roll)], [0.0, np.sin(roll), np.cos(roll)]])
        about_vertical = np.array([[np.cos(heading), -np.sin(heading), 0.0], [np.sin(heading), np.cos(heading), 0.0], [0.0, 0.0, 1.0]])
        self._joints = hand_shape(side, length_m, bend) @ (about_vertical @ about_fingers).T
        self._flesh = self._joints
        if solid:
            along_bones = []
            for a, b in BONES:
                steps = int(np.ceil(np.linalg.norm(self._joints[b] - self._joints[a]) / self.radius_m))
                along_bones.append(self._joints[a] + (self._joints[b] - self._joints[a]) * np.linspace(0.0, 1.0, steps + 1)[:, None])
            self._flesh = np.concatenate(along_bones)

    def joints(self, scene_time: np.ndarray) -> np.ndarray:
        """World positions (..., 21, 3) of the joint centers at the given scene times (...)."""
        return self.wrist_path(scene_time)[..., None, :] + self._joints

    def flesh(self, scene_time: float) -> np.ndarray:
        """Centers (N, 3) of the balls that make up the hand's volume at one instant."""
        return self.wrist_path(scene_time) + self._flesh


# ---------------------------------------------------------------------------
# The recorder
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Quirks:
    """Irregularities of the real recorder; the defaults are those of the demo recordings.

    Frames are named ``(serial, "color" or "depth", n)``, where n counts that
    stream's frames from the camera's first one.
    """

    # Share of rows that repeat the previous color image; as many again repeat the
    # previous depth image. 0.12 to 0.22 in the demo recordings; 0 switches it off.
    repeated_rows: float = 0.16
    # Depth is exposed this fraction of a frame period before color (8.15 ms of
    # 16.8 ms in the demo recordings); 0 makes the two simultaneous.
    depth_lead_frames: float = 0.485
    # When each camera delivers its first color frame, in seconds of scene time.
    # Camera SIDE started 0.3 s after camera FRONT in the demo recordings.
    start_s: Mapping[str, float] = field(default_factory=lambda: {SIDE: 0.3})
    # Frames the camera produced that never reached the disk.
    dropped: tuple[tuple[str, str, int], ...] = ()
    # Frames listed in timestamps.csv whose image file is absent.
    missing_files: tuple[tuple[str, str, int], ...] = ()
    # False gives every camera its own hardware clock instead of the computer's.
    shared_clock: bool = True
    # How much later than the true exposure a camera's time stamps read, in seconds
    # (frames are stamped on arrival, and delivery takes each camera its own time).
    timestamp_lag_s: Mapping[str, float] = field(default_factory=dict)


NO_QUIRKS = Quirks(repeated_rows=0.0, depth_lead_frames=0.0, start_s={})


@dataclass
class CameraTruth:
    """What is true of one camera, and what a correct reader must list for it.

    A stream's distinct frames are listed in the order a reader must list them:
    ``*_time`` on the recording's timeline, ``*_file`` the number in the image file
    name, ``*_frame`` the frame's number n in its stream.
    """

    color: Sensor
    depth: Sensor
    color_time: np.ndarray
    color_file: np.ndarray
    color_frame: np.ndarray
    depth_time: np.ndarray
    depth_file: np.ndarray
    depth_frame: np.ndarray
    rows: int  # rows of timestamps.csv
    depth_scene_time: np.ndarray  # when each depth frame n was exposed, dropped ones included
    # Add this to a time on the recording's timeline, as read from this camera, to
    # get scene time.
    scene_minus_recording_s: float

    @property
    def world_from_color(self) -> Rigid:
        return Rigid(self.color.R, self.color.t)


@dataclass
class Truth:
    """Everything known about one synthetic recording."""

    folder: Path
    hands: tuple[Hand, ...]
    cameras: dict[str, CameraTruth]

    def scene_time(self, serial: str, recording_time: np.ndarray) -> np.ndarray:
        """Scene time at which that camera's clock showed ``recording_time``."""
        return np.asarray(recording_time, dtype=float) + self.cameras[serial].scene_minus_recording_s

    def time_offset_s(self, serial: str, reference: str = FRONT) -> float:
        """What must be added to that camera's times to put them on the timeline of camera ``reference``."""
        return self.cameras[serial].scene_minus_recording_s - self.cameras[reference].scene_minus_recording_s

    def depth_image(self, serial: str, frame: int) -> np.ndarray:
        """The raw depth image of that camera's depth frame number ``frame``."""
        camera = self.cameras[serial]
        return _render_depth(_table_depth(camera.depth), camera.depth, self.hands, camera.depth_scene_time[frame])

    def rig(self, reference: str = FRONT) -> RigCalibration:
        """What a perfect calibration step would produce with camera ``reference`` as the reference."""
        up = np.array([0.0, 0.0, 1.0])
        # The table as each color sensor sees it: its normal, and the sensor's height above it.
        planes = {s: Plane(up @ c.color.R, float(c.color.t[2])) for s, c in self.cameras.items()}
        # The reference first, as the calibration lists the cameras.
        order = [reference, *(s for s in self.cameras if s != reference)]
        return RigCalibration(
            reference=reference,
            world_from_camera={s: self.world_from_scene(reference).compose(self.cameras[s].world_from_color) for s in order},
            table_plane=planes,
            time_offset_s={s: self.time_offset_s(s, reference) for s in self.cameras},
            reports={s: {"grade": "good"} for s in self.cameras if s != reference},
        )

    def world_from_scene(self, reference: str = FRONT) -> Rigid:
        """Where a point of the scene lies in the world frame that has camera ``reference`` as the reference: its table frame.

        The scene's own frame is FRONT's table frame, so for FRONT nothing moves.
        """
        if reference == FRONT:
            return Rigid(np.eye(3), np.zeros(3))
        color = self.cameras[reference].color
        table = Plane(np.array([0.0, 0.0, 1.0]) @ color.R, float(color.t[2]))
        return table_from_camera(table).compose(self.cameras[reference].world_from_color.inverse())


def color_level(frame: int) -> int:
    """Gray level of the color image of a camera's n-th color frame."""
    return 40 + (37 * frame) % 180


def _table_depth(sensor: Sensor) -> np.ndarray:
    """Raw depth image of the bare table; ``_NOTHING`` where a ray misses it or meets it too far away."""
    v, u = np.mgrid[0:sensor.height, 0:sensor.width]
    direction = sensor.rays(u, v) @ sensor.R.T
    # A ray (x, y, 1) scaled by s has depth s; it meets the table where its world height is zero.
    with np.errstate(divide="ignore"):
        depth = -sensor.t[2] / direction[..., 2]
    seen = (direction[..., 2] < 0) & (depth < MAX_DEPTH_M)
    return np.where(seen, np.round(depth / DEPTH_UNIT_M), _NOTHING).astype(np.uint16)


def _render_depth(table: np.ndarray, sensor: Sensor, hands: tuple[Hand, ...], scene_time: float) -> np.ndarray:
    """Raw depth image (uint16, in depth units, 0 = no data) of the table and the hands at one instant."""
    image = table.copy()
    for hand in hands:
        _draw_spheres(image, sensor, hand.flesh(scene_time), hand.radius_m)
    image[image == _NOTHING] = 0
    return image


def _draw_spheres(image: np.ndarray, sensor: Sensor, centers_world: np.ndarray, radius: float) -> None:
    """Lower ``image`` to the near surface of every sphere that is nearer than what is there."""
    centers = sensor.from_world(centers_world)
    reach = int(np.ceil(sensor.fx * radius / centers[:, 2].min())) + 1  # half-width in pixels of the largest disc
    dv, du = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    u = np.round(sensor.fx * centers[:, 0] / centers[:, 2] + sensor.cx).astype(int)[:, None, None] + du
    v = np.round(sensor.fy * centers[:, 1] / centers[:, 2] + sensor.cy).astype(int)[:, None, None] + dv
    rays = sensor.rays(u, v)
    # The point s * ray lies on a sphere with center c when |s ray - c|^2 = r^2, a
    # quadratic in s whose smaller root is the near surface.
    a = (rays**2).sum(axis=-1)
    b = (rays * centers[:, None, None, :]).sum(axis=-1)
    c = (centers**2).sum(axis=-1)[:, None, None] - radius**2
    root = b * b - a * c
    hit = (root >= 0) & (u >= 0) & (u < sensor.width) & (v >= 0) & (v < sensor.height)
    near = (b[hit] - np.sqrt(root[hit])) / a[hit]
    np.minimum.at(image, (v[hit], u[hit]), np.round(near / DEPTH_UNIT_M).astype(np.uint16))


def _rows(frames: int, split: np.ndarray, dropped: dict[str, set[int]]) -> list[tuple[int, int]]:
    """The (color frame, depth frame) pair saved in each row of one camera's table.

    The recorder saves a pair whenever either stream delivers a new frame. Mostly
    both are new. In a ``split`` period depth arrives alone and is saved with the
    previous color image, then color arrives and is saved with that same depth
    image. A dropped frame leaves the other stream's frame to be saved with a
    repeat as well.
    """
    rows: list[tuple[int, int]] = []
    color = depth = None  # the frame each stream delivered last
    for n in range(frames):
        new_color, new_depth = n not in dropped["color"], n not in dropped["depth"]
        if new_color and new_depth and split[n] and color is not None:
            rows += [(color, n), (n, n)]
        elif new_color and new_depth:
            rows.append((n, n))
        elif new_depth and color is not None:
            rows.append((color, n))
        elif new_color and depth is not None:
            rows.append((n, depth))
        color = n if new_color else color
        depth = n if new_depth else depth
    return rows


def write_recording(folder: Path, hands: tuple[Hand, ...] = (), *, frames: int = 30, fps: float = 60.0, scale: float = 1.0,
                    quirks: Quirks = Quirks(), epoch_ms: float = EPOCH_MS, layout: Mapping[str, _CameraDesign] | None = None) -> Truth:
    """Write a recording of ``frames`` frame periods of the scene and return what is true of it.

    ``scale`` shrinks the images of both streams: the depth lookups of calibration
    and reconstruction need the full size, the reader does not. ``epoch_ms`` is
    what the computer's clock shows at scene time zero. ``layout`` places the
    cameras (one of ``LAYOUTS``); without it they are placed as in the demo recordings.
    """
    rng = np.random.default_rng(0)  # seeded, so the same rows repeat on every run
    sensors: dict[str, tuple[Sensor, Sensor]] = {}
    listed: dict[str, dict] = {}
    for serial, design in (layout or _RIG).items():
        color, depth, rotation, shift = _sensors(design, scale)
        sensors[serial] = (color, depth)
        start = quirks.start_s.get(serial, 0.0)
        # A camera that starts late records fewer frames: all cameras stop together.
        n = np.arange(frames - round(start * fps))
        if len(n) == 0:
            raise ValueError(f"camera {serial} starts {start} s into a scene that lasts only {frames} frames")
        scene_time = {"color": start + n / fps, "depth": start + (n - quirks.depth_lead_frames) / fps}
        origin_ms = epoch_ms if quirks.shared_clock else HARDWARE_CLOCK_MS[serial]
        lag = quirks.timestamp_lag_s.get(serial, 0.0)
        stamp_ms = {kind: origin_ms + (t + lag) * 1000.0 for kind, t in scene_time.items()}
        dropped = {kind: {i for s, k, i in quirks.dropped if (s, k) == (serial, kind)} for kind in scene_time}
        # A share q of rows repeating color takes q / (1 - q) split periods per frame.
        split = rng.random(len(n)) < quirks.repeated_rows / (1.0 - quirks.repeated_rows)
        rows = _rows(len(n), split, dropped)

        camera_folder = Path(folder) / serial
        camera_folder.mkdir(parents=True)
        (camera_folder / "calibration.json").write_text(json.dumps(_calibration_json(serial, color, depth, rotation, shift), indent=2))
        # The real recorder writes this file too. Its name starts like a depth image's.
        (camera_folder / "depth_scale.txt").write_text(f"{DEPTH_UNIT_M}\r\n")
        with open(camera_folder / "timestamps.csv", "w", newline="") as f:
            table = csv.writer(f)
            table.writerow(["idx", "ts_ms", "color_ts_ms", "depth_ts_ms", "color_fn", "depth_fn", "ts_domain"])
            for idx, (c, d) in enumerate(rows):
                # The recorder's general time stamp is that of the depth frame.
                table.writerow([idx, stamp_ms["depth"][d], stamp_ms["color"][c], stamp_ms["depth"][d],
                                FIRST_COUNTER["color"] + c, FIRST_COUNTER["depth"] + d,
                                "system_time" if quirks.shared_clock else "hardware_clock"])

        # Every row gets its own pair of image files; a repeat is the same image saved again.
        table_depth = _table_depth(depth)
        first_row: dict[str, dict[int, int]] = {"color": {}, "depth": {}}
        latest: dict[str, bytes] = {}
        for idx, pair in enumerate(rows):
            for kind, i, name in zip(("color", "depth"), pair, (f"color_{idx:06d}.jpg", f"depth_{idx:06d}.png")):
                new = i not in first_row[kind]
                if new and kind == "color":
                    latest[kind] = cv2.imencode(".jpg", np.full((color.height, color.width, 3), color_level(i), np.uint8))[1].tobytes()
                elif new:
                    latest[kind] = cv2.imencode(".png", _render_depth(table_depth, depth, hands, scene_time[kind][i]), _PNG_FAST)[1].tobytes()
                first_row[kind].setdefault(i, idx)
                if not (new and (serial, kind, i) in quirks.missing_files):
                    (camera_folder / name).write_bytes(latest[kind])

        listed[serial] = {"rows": len(rows), "depth_scene_time": scene_time["depth"]}
        for kind in ("color", "depth"):
            kept = np.array([i for i in first_row[kind] if (serial, kind, i) not in quirks.missing_files])
            listed[serial][kind] = {"frame": kept, "file": np.array([first_row[kind][i] for i in kept]), "ms": stamp_ms[kind][kept]}

    # The timeline starts at the earliest frame on disk: of all cameras when they
    # share a clock, of each camera on its own when they do not.
    earliest_ms = {s: min(entry["color"]["ms"].min(), entry["depth"]["ms"].min()) for s, entry in listed.items()}
    cameras: dict[str, CameraTruth] = {}
    for serial, entry in listed.items():
        zero_ms = min(earliest_ms.values()) if quirks.shared_clock else earliest_ms[serial]
        origin_ms = epoch_ms if quirks.shared_clock else HARDWARE_CLOCK_MS[serial]
        cameras[serial] = CameraTruth(
            color=sensors[serial][0], depth=sensors[serial][1],
            color_time=(entry["color"]["ms"] - zero_ms) / 1000.0, color_file=entry["color"]["file"], color_frame=entry["color"]["frame"],
            depth_time=(entry["depth"]["ms"] - zero_ms) / 1000.0, depth_file=entry["depth"]["file"], depth_frame=entry["depth"]["frame"],
            rows=entry["rows"], depth_scene_time=entry["depth_scene_time"],
            scene_minus_recording_s=(zero_ms - origin_ms) / 1000.0 - quirks.timestamp_lag_s.get(serial, 0.0),
        )
    return Truth(folder=Path(folder), hands=tuple(hands), cameras=cameras)


# ---------------------------------------------------------------------------
# The detectors
# ---------------------------------------------------------------------------


def detect(truth: Truth, serial: str, *, models: tuple[str, ...] = ("mediapipe", "rtmpose"), pixel_noise: float = 0.0,
           disagreement_px: float = 0.0, missing: tuple[tuple[float, float], ...] = (),
           phantom: tuple[np.ndarray, tuple[float, float]] | None = None, label: float = 0.95, seed: int = 0) -> Detections2D:
    """What the hand detectors would report for the color frames a correct reader lists for one camera.

    Every model reports every hand of the scene at the true pixel positions of its
    joints, hidden or not, plus Gaussian noise of ``pixel_noise`` pixels per axis,
    drawn separately for each model. Models after the first also carry a fixed
    displacement per joint of about ``disagreement_px`` pixels, the way two
    detectors trained on different data place a joint differently. Nothing is
    reported during the ``missing`` spans (from, to) of scene time. ``phantom`` adds
    a hand that is not there, reported by the first model only: joint positions
    (21, 3) in the world and the span of scene time during which it is reported.

    As with the real detectors, only "mediapipe" reports which hand it sees: ``label``
    times +1 for a right hand, -1 for a left one. The hands of a frame are listed
    in arbitrary order from slot 0, because slots carry no identity.
    """
    rng = np.random.default_rng(seed)
    camera = truth.cameras[serial]
    scene_time = truth.scene_time(serial, camera.color_time)
    n = len(scene_time)
    shown = np.array([not any(a <= t < b for a, b in missing) for t in scene_time])

    keypoints, scores, handedness = {}, {}, {}
    for m, model in enumerate(models):
        keypoints[model] = np.full((n, MAX_HANDS, N_KEYPOINTS, 2), np.nan, dtype=np.float32)
        scores[model] = np.zeros((n, MAX_HANDS, N_KEYPOINTS), dtype=np.float32)
        handedness[model] = np.zeros((n, MAX_HANDS), dtype=np.float32)
        reported = []  # per hand: pixels (frames, 21, 2), the side the model names, the frames in which it is reported
        for hand in truth.hands:
            pixels = camera.color.project(hand.joints(scene_time)) + rng.normal(0.0, pixel_noise, (n, N_KEYPOINTS, 2))
            if m > 0:
                pixels = pixels + rng.normal(0.0, disagreement_px, (N_KEYPOINTS, 2))
            side = label * (1.0 if hand.side == "right" else -1.0) if model == "mediapipe" else 0.0
            reported.append((pixels, side, shown))
        if phantom is not None and m == 0:
            joints, (a, b) = phantom
            reported.append((np.broadcast_to(camera.color.project(joints), (n, N_KEYPOINTS, 2)), 0.0, (scene_time >= a) & (scene_time < b)))
        for k in range(n):
            present = [r for r in reported if r[2][k]]
            for slot, i in enumerate(rng.permutation(len(present))):
                keypoints[model][k, slot] = present[i][0][k]
                scores[model][k, slot] = 1.0
                handedness[model][k, slot] = present[i][1]
    return Detections2D(time=camera.color_time.copy(), frame=np.arange(n), keypoints=keypoints, scores=scores,
                        handedness=handedness, unreadable=np.zeros(n, dtype=bool))
