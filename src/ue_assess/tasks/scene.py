"""The table as the cameras see it: height maps and flattened views.

Everything the event detectors need to know about the apparatus is measured in the
world frame (meters on and above the table), so that it does not matter where the
cameras are or how the apparatus is turned:

* a *height map* is the table seen from straight above, each cell holding the height
  of the highest surface there, built from the cameras' depth images;
* a *flattened view* is what one camera sees of a horizontal plane at a chosen
  height (the table, the top face of a board, the tops of a row of pegs), resampled
  to a regular grid in millimeters. Markings lying in that plane appear undistorted
  and at true scale; anything above or below the plane appears shifted, which is
  itself useful for telling a peg top from the hole beneath it.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ue_assess.geometry.calibrate import RigCalibration
from ue_assess.io.recording import Camera, Recording, RecordingError

# Half the side of the square of table that is mapped when no hand was tracked,
# centered where the cameras' optical axes meet the table. The Box and Blocks and
# Functional Dexterity detectors map it in addition to where the hands went. It has
# to contain the apparatus, and where the cameras point only roughly indicates
# where that is. The apparatus reached up to 0.40 m from that point in the three
# demo recordings (a corner of the box). A camera that looks farther out over the
# table puts the point farther from the apparatus, so the half-width is half as
# much again.
LOOKED_AT_HALF_M = 0.6
# How far from a camera, in depth (along its optical axis), its depth points are
# used. The depth sensors' noise grows with the square of the depth, to 1.5 cm here
# (geometry.plane.depth_noise_m), and the apparatus is well inside it: its center
# was 0.6 to 0.8 m from the cameras in the demo recordings. When a camera's optical
# axis meets the table beyond this range, as it does for a camera 0.45 m above the
# table (the demo cameras' height) tilted down by less than 14.5 degrees, the
# camera's depth there is not used and that point gives no indication of where the
# apparatus is.
DEPTH_RANGE_M = 1.8


@dataclass(frozen=True)
class Region:
    """An axis-aligned rectangle on the table, in world meters."""

    x0: float
    y0: float
    x1: float
    y1: float

    def grid(self, cell_m: float) -> tuple[np.ndarray, np.ndarray]:
        """Cell-center coordinates: 1D arrays of x (columns) and y (rows)."""
        xs = np.arange(self.x0 + cell_m / 2, self.x1, cell_m)
        ys = np.arange(self.y0 + cell_m / 2, self.y1, cell_m)
        return xs, ys

    def cell_of(self, xy: np.ndarray, cell_m: float) -> np.ndarray:
        """Fractional (column, row) of world points (..., 2) in this region's grid."""
        xy = np.asarray(xy, dtype=float)
        return np.stack([(xy[..., 0] - self.x0) / cell_m - 0.5, (xy[..., 1] - self.y0) / cell_m - 0.5], axis=-1)

    def point_of(self, cells: np.ndarray, cell_m: float) -> np.ndarray:
        """World (x, y) of fractional (column, row) grid positions."""
        cells = np.asarray(cells, dtype=float)
        return np.stack([self.x0 + (cells[..., 0] + 0.5) * cell_m, self.y0 + (cells[..., 1] + 0.5) * cell_m], axis=-1)


class TableScene:
    """Access to one recording's images and depth in table coordinates."""

    def __init__(self, recording: Recording, rig: RigCalibration):
        self.recording = recording
        self.rig = rig
        self.serials = [s for s in rig.linked if s in recording.cameras] or [rig.reference]
        self.cameras: dict[str, Camera] = {s: recording.cameras[s] for s in self.serials}
        # Per camera, the color and depth frames whose file could not be decoded (see
        # ``color_frame`` and ``depth_frame``).
        self.unreadable_color: dict[str, set[int]] = {s: set() for s in self.serials}
        self.unreadable_depth: dict[str, set[int]] = {s: set() for s in self.serials}

    # -- frames -----------------------------------------------------------------

    def color_index(self, serial: str, t: float) -> int:
        """Color frame of a camera nearest to time ``t`` on the common timeline."""
        cam = self.cameras[serial]
        own = t - self.rig.time_offset_s.get(serial, 0.0)
        i = int(np.searchsorted(cam.color_time, own))
        i = min(max(i, 0), cam.n_color - 1)
        if i > 0 and abs(cam.color_time[i - 1] - own) <= abs(cam.color_time[i] - own):
            i -= 1
        return i

    def color_frame(self, serial: str, i: int) -> np.ndarray | None:
        """Color frame ``i`` of a camera; None when its file cannot be decoded.

        A damaged picture cannot be replaced by a blank one: in a black picture no
        hole of a peg board is darker than the board around it, which reads as every
        hole filled. Each test instead treats the instant as one at which this camera
        dropped its frame, and the frame is recorded in ``unreadable_color``.
        """
        try:
            return self.cameras[serial].read_color(i)
        except RecordingError:
            self.unreadable_color[serial].add(i)
            return None

    def color(self, serial: str, t: float) -> np.ndarray | None:
        """Color frame of a camera nearest to time ``t`` on the common timeline; None when it cannot be decoded."""
        return self.color_frame(serial, self.color_index(serial, t))

    def depth_frame(self, serial: str, j: int) -> np.ndarray:
        """Depth frame ``j`` of a camera, raw; all zeros when its file cannot be decoded.

        Zero is the depth sensor's own value for "no reading", and every use of a
        depth image treats it as missing. A damaged file is treated as a frame in
        which the sensor read nothing: the frame is recorded in ``unreadable_depth``
        and the test is read without it.
        """
        camera = self.cameras[serial]
        try:
            return camera.read_depth(j)
        except RecordingError:
            self.unreadable_depth[serial].add(j)
            return np.zeros((camera.calibration.depth.height, camera.calibration.depth.width), np.uint16)

    def depth(self, serial: str, t: float) -> np.ndarray:
        """Depth frame of a camera nearest to time ``t`` on the common timeline, raw."""
        j, _ = self.cameras[serial].depth_index_at(t - self.rig.time_offset_s.get(serial, 0.0))
        return self.depth_frame(serial, j)

    def depth_index_near(self, serial: str, t: float, max_gap_s: float) -> int | None:
        """The depth frame of a camera taken within ``max_gap_s`` of time ``t``, or None.

        Where frames were lost in recording, the nearest depth image can be further
        away in time. The camera did not see that instant, and an image from another
        moment must not be used in its place.
        """
        j, gap = self.cameras[serial].depth_index_at(t - self.rig.time_offset_s.get(serial, 0.0))
        return j if abs(gap) <= max_gap_s else None

    # -- geometry ---------------------------------------------------------------

    def to_pixels(self, serial: str, points_world: np.ndarray) -> np.ndarray:
        """Project world points (..., 3) into a camera's color image."""
        cam = self.cameras[serial]
        return cam.calibration.color.project(self.rig.world_from_camera[serial].inverse().apply(points_world))

    def camera_position(self, serial: str) -> np.ndarray:
        return self.rig.world_from_camera[serial].t

    def cloud(self, serial: str, t: float, max_range_m: float = DEPTH_RANGE_M) -> np.ndarray:
        """Depth points of one camera at time ``t`` in world coordinates, (N, 3)."""
        points, _ = self.cameras[serial].calibration.depth_points(self.depth(serial, t), max_range_m)
        return self.rig.world_from_camera[serial].apply(points)

    def height_map(self, t: float, region: Region, cell_m: float = 0.004, serials: list[str] | None = None,
                   max_height_m: float = 0.5) -> np.ndarray:
        """Highest surface above each table cell at time ``t`` (meters; NaN = unseen).

        Points from all given cameras are pooled. Cells no camera can see (behind a
        wall of the apparatus, under the arm) stay NaN rather than being guessed.
        Points more than 3 cm below the table, at ``max_height_m`` or higher, or
        beyond ``DEPTH_RANGE_M`` from their camera are left out.
        """
        xs, ys = region.grid(cell_m)
        out = np.full((len(ys), len(xs)), -np.inf, dtype=np.float32)
        for serial in serials or self.serials:
            p = self.cloud(serial, t)
            col = np.floor((p[:, 0] - region.x0) / cell_m).astype(int)
            row = np.floor((p[:, 1] - region.y0) / cell_m).astype(int)
            ok = (col >= 0) & (col < len(xs)) & (row >= 0) & (row < len(ys)) & (p[:, 2] > -0.03) & (p[:, 2] < max_height_m)
            np.maximum.at(out, (row[ok], col[ok]), p[ok, 2].astype(np.float32))
        out[~np.isfinite(out)] = np.nan
        return out

    def flatten(self, serial: str, image: np.ndarray, region: Region, height_m: float, cell_m: float = 0.001) -> np.ndarray:
        """One camera's view of the horizontal plane at ``height_m``, on a metric grid.

        Returns an image whose pixel (row, col) shows the camera's color at world
        point (x, y, height_m) of that grid cell; black where the plane point falls
        outside the camera image.
        """
        xs, ys = region.grid(cell_m)
        gx, gy = np.meshgrid(xs, ys)
        uv = self.to_pixels(serial, np.stack([gx, gy, np.full_like(gx, height_m)], axis=-1))
        return cv2.remap(image, uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    def sample(self, serial: str, image: np.ndarray, points_world: np.ndarray) -> np.ndarray:
        """Image values at world points (..., 3), bilinear; NaN outside the image."""
        uv = self.to_pixels(serial, points_world)
        flat = uv.reshape(-1, 2).astype(np.float32)
        inside = np.isfinite(flat).all(axis=1) & (flat[:, 0] >= 0) & (flat[:, 0] <= image.shape[1] - 1) & (flat[:, 1] >= 0) & (flat[:, 1] <= image.shape[0] - 1)
        safe = np.where(inside[:, None], flat, 0.0).astype(np.float32)
        values = cv2.remap(image, safe[:, 0].reshape(-1, 1), safe[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).astype(float)
        values = values.reshape(len(flat), -1)
        values[~inside] = np.nan
        return values.reshape(uv.shape[:-1] + ((image.shape[2],) if image.ndim == 3 else ()))

    def clear_view(self, serial: str, depth_raw: np.ndarray, points_world: np.ndarray, tolerance_m: float = 0.02) -> np.ndarray:
        """Whether a camera sees each world point unobstructed.

        Three-valued, as int8: 1 = the depth sensor measures a surface at the point's
        own depth, to within ``tolerance_m``, or farther away (clear view); 0 = it
        measures something nearer than that (the point is hidden behind a hand, an
        arm or another object); -1 = no depth reading there or the point is outside
        the image (cannot tell).
        """
        cam = self.cameras[serial]
        in_camera = self.rig.world_from_camera[serial].inverse().apply(points_world)
        pixels = cam.calibration.color.project(in_camera)
        seen = cam.calibration.depth_at_color_pixels(depth_raw, np.nan_to_num(pixels, nan=-100.0))
        expected = in_camera[..., 2]
        out = np.full(expected.shape, -1, dtype=np.int8)
        known = np.isfinite(seen) & np.isfinite(pixels).all(-1)
        out[known & (np.abs(seen - expected) <= tolerance_m)] = 1
        out[known & (seen < expected - tolerance_m)] = 0
        # A reading farther than the point means the point itself is not a surface
        # (we are looking through where it would be); the view is clear.
        out[known & (seen > expected + tolerance_m)] = 1
        return out

    def working_region(self, hand_xy: np.ndarray | None = None, margin_m: float = 0.25) -> Region:
        """Part of the table worth mapping: around where the hand has been, or else
        around the spot the cameras look at.

        With hand positions, it is the rectangle from their 1st to their 99th
        percentile, widened by ``margin_m`` on every side. Without, it is the square
        of half-side ``LOOKED_AT_HALF_M`` around the spot. That spot is the mean of the points where the cameras' optical axes meet the
        table, counting only those within ``DEPTH_RANGE_M``. If none does, it is the
        middle of the table the cameras' depth sensors see halfway through the recording.
        """
        if hand_xy is not None and np.isfinite(hand_xy).any():
            lo = np.nanpercentile(hand_xy, 1, axis=0) - margin_m
            hi = np.nanpercentile(hand_xy, 99, axis=0) + margin_m
            return Region(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
        hits = []
        for serial in self.serials:
            T = self.rig.world_from_camera[serial]
            direction = T.rotate(np.array([0.0, 0.0, 1.0]))
            # Along the unit optical axis, distance and depth are the same.
            if direction[2] < -1e-3 and -T.t[2] / direction[2] <= DEPTH_RANGE_M:
                hits.append((T.t - T.t[2] / direction[2] * direction)[:2])
        center = np.mean(hits, axis=0) if hits else self._table_seen()
        low, high = center - LOOKED_AT_HALF_M, center + LOOKED_AT_HALF_M
        return Region(float(low[0]), float(low[1]), float(high[0]), float(high[1]))

    def _table_seen(self) -> np.ndarray:
        """Middle (x, y) of the table the cameras' depth sensors see at the middle of the recording: the median of their
        depth points within 2 cm of the table top, or the origin when there are none."""
        start, end = self.recording.overlap
        points = np.concatenate([self.cloud(serial, 0.5 * (start + end)) for serial in self.serials])
        on_table = points[np.abs(points[:, 2]) < 0.02, :2]
        return np.median(on_table, axis=0) if len(on_table) else np.zeros(2)
