"""Work out where the cameras are relative to the table and to each other.

The recordings carry each camera's factory calibration but nothing that relates one
camera to the other. That relation is recovered from the recording itself:

1. Each camera measures the table top with its own depth sensor. That fixes the
   camera's height above the table and its tilt, to a few millimeters and a few
   tenths of a degree, because it averages over a hundred thousand depth points.
2. Seen from above, the only things still unknown between two cameras are a turn
   about the vertical and a shift along the table: three numbers. They are solved
   from the moving hand, which both cameras watch: every hand keypoint seen by both
   at the same instant must lie on both viewing rays.

Solving all six degrees of freedom from the hand alone does not work well. The hand
stays in a small part of each image, which leaves rotation and translation free to
trade against each other; in tests the table then came out tilted by up to 12
degrees between the two cameras. Anchoring both cameras to the table removes that
freedom.

The world frame used by everything downstream is the *table frame* of the reference
camera: z points up out of the table, the origin lies on the table directly below the
reference camera, and x runs along the table in the direction that camera looks.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from ue_assess.geometry.camera import Intrinsics, Rigid
from ue_assess.geometry.markers import relate_cameras_by_board
from ue_assess.geometry.plane import Plane, fit_table_plane
from ue_assess.geometry.triangulate import closest_point_to_rays
from ue_assess.io.recording import Camera, RecordingError
from ue_assess.numeric import missing_is_fine
from ue_assess.pose.extract import Detections2D
from ue_assess.pose.hand_models import BONES, PALM
from ue_assess.workspace import write_json

# Thresholds for the calibration grade shown in the app. Reprojection error is the
# median distance, in pixels, between where a triangulated keypoint lands in an image
# and where the detector saw it, measured on frames that were held out of the fit. At
# the working distance of about 0.8 m one pixel is about 1.3 mm.
GOOD = {"reprojection_px": 3.0, "split_angle_deg": 1.5, "split_shift_mm": 15.0, "frames": 100}
FAIR = {"reprojection_px": 6.0, "split_angle_deg": 3.0, "split_shift_mm": 30.0, "frames": 40}

# A triangulated joint center lies inside the hand, a little behind the skin that the
# depth sensor sees. How far behind scales with the size of the hand: about 8 mm
# for our adult's hand, whose palm (wrist to middle knuckle) measures 71 mm, hence
# 0.11 palm lengths. It cannot be solved for along with the camera pose, because
# lengthening the distance between the cameras moves every triangulated joint away
# from both of them just as a larger offset would. A hand that is unusually thick or
# thin for its length shifts the result by a few millimeters at most (4 mm of
# offset moved the second camera by 5.5 mm in a test).
SKIN_TO_JOINT_PER_PALM = 0.11
# Depth readings further than this from where the solved geometry puts the joint do
# not belong to that joint (another finger or an object is in the way, or the reading
# fell through to the table) and are left out of the second pass of the fit.
DEPTH_OUTLIER_M = 0.02


def table_from_camera(plane: Plane) -> Rigid:
    """Transform from a camera frame to that camera's table frame."""
    z = plane.normal
    forward = np.array([0.0, 0.0, 1.0])
    x = forward - (forward @ z) * z
    if np.linalg.norm(x) < 1e-6:
        # Camera looking straight down: any horizontal direction will do.
        x = np.array([1.0, 0.0, 0.0]) - z[0] * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])
    foot = -plane.d * z  # point of the table directly below the camera
    return Rigid(R, -R @ foot)


def _depth_image(camera: Camera, i: int, unreadable: set[int]) -> np.ndarray | None:
    """Depth frame ``i``, or None when its file cannot be decoded.

    A damaged file is treated as a frame without depth measurements, just as a
    damaged color image is a frame without a picture. It is recorded in
    ``unreadable`` and the calibration continues without it.
    """
    try:
        return camera.read_depth(i)
    except RecordingError:
        unreadable.add(i)
        return None


# How many of a camera's frames with a hand are used to distinguish the table from
# other flat surfaces. The hand only has to show which surface it works on.
HAND_FRAMES_FOR_TABLE = 150


def hand_positions(camera: Camera, det: Detections2D, unreadable: set[int]) -> np.ndarray:
    """Positions of the palm joints of the hands a camera saw, in its color frame: (N, 3) meters.

    Every hand found by any model counts, in frames spread over the recording (up
    to HAND_FRAMES_FOR_TABLE per model): the hand doing the test, a hand resting
    beside the apparatus, the examiner's. Only hands with all palm joints found are
    used. Each joint is placed at the depth the camera's own depth sensor read there.
    """
    palm = list(PALM)
    points = []
    for model in det.models:
        found = np.isfinite(det.keypoints[model][:, :, palm]).all(axis=(2, 3))  # (frames, hands)
        with_hand = np.nonzero(found.any(axis=1))[0]
        if len(with_hand) == 0:
            continue
        picks = with_hand[np.unique(np.linspace(0, len(with_hand) - 1, HAND_FRAMES_FOR_TABLE).astype(int))]
        rows, slots = np.nonzero(found[picks])
        keypoints = det.keypoints[model][picks[rows], slots]
        depth = lift_with_depth(camera, det.frame[picks[rows]], keypoints, unreadable)[:, palm]
        points.append(camera.calibration.color.deproject(keypoints[:, palm], depth).reshape(-1, 3))
    points = np.concatenate(points) if points else np.zeros((0, 3))
    return points[np.isfinite(points).all(axis=1)]


def estimate_table_plane(camera: Camera, det: Detections2D | None, unreadable: set[int], n_frames: int = 15) -> tuple[Plane, dict]:
    """Table plane in the camera's color frame, from depth frames spread over the recording.

    The fit runs on the per-pixel median of the frames. The median drops a hand or
    arm that covers part of the table in some frames and averages down the depth
    noise; with single frames, the plane of one demo camera came out up to
    0.9 degrees and 4 mm different between recordings made minutes apart with the
    cameras untouched, and with the median to within about 0.1 degrees and 1 mm.

    ``det`` are the camera's hand detections. With them the table is the flat
    surface the hand works on, which need not be the largest one in view.
    Depth frames that cannot be read are added to ``unreadable`` and left out.
    """
    picks = np.unique(np.linspace(0, camera.n_depth - 1, n_frames + 2)[1:-1].astype(int))
    images = [image for image in (_depth_image(camera, int(i), unreadable) for i in picks) if image is not None]
    if not images:
        raise RecordingError(f"none of the {len(picks)} depth images of camera {camera.serial} chosen to find the table "
                             "could be read; its depth files may be damaged")
    stack = np.stack(images).astype(np.float32)
    stack[stack == 0] = np.nan
    seen = np.isfinite(stack).sum(axis=0)
    with missing_is_fine():  # pixels with no reading in any frame
        median = np.nanmedian(stack, axis=0)
    # A pixel measured in fewer than half the frames is at an edge or on something
    # that moved; leave it out.
    median[seen < max(1, len(images) // 2)] = 0
    points, _ = camera.calibration.depth_points(np.nan_to_num(median).astype(np.uint16), max_range_m=1.8)
    return fit_table_plane(points, hand_points=None if det is None else hand_positions(camera, det, unreadable))


# Two detections are of the same hand when their centers lie within this many palm
# lengths of each other (a palm length being wrist to middle knuckle in the picture).
# Two models place the same hand a small fraction of that apart; two hands side by
# side are at least a palm's width, about 0.9 palm lengths, apart.
SAME_HAND = 0.6
# Where two models found the same hand, a joint counts only if they place it within
# this many palm lengths of each other; further apart, one of them has it wrong.
# On the demo recordings' hands (palm 61 px at the median) it is 7 px, about twice
# the 3 px a "good" calibration allows, and it kept two thirds of the joints that
# both models found (their median disagreement was 0.08 palm lengths).
MODELS_AGREE_WITHIN = 0.12
# A hand is followed from one analyzed frame to the next if its center has moved
# less than this speed allows in the time between them, in palm lengths a second.
# Being a speed, it holds at any frame rate and however many frames are skipped
# (Settings.frame_stride). It is one palm length per frame at the 59.5 frames a
# second the cameras delivered in the demo recordings, and about 4 m/s for the
# demo's 7 cm palm; there, 99% of a lone hand's moves from one frame to the next
# were slower than 40 palm lengths a second (up to 56 in the Box and Block Test,
# the fastest). After a gap the hand has to reappear within one step's reach of
# where it was lost.
FOLLOW_SPEED = 59.5
# A hand that reappears after this long is not taken for the one that was lost,
# because by then another hand may have come to the same place. The detectors miss a
# hand for a few frames at a time: in the demo recordings 51 of the 72 gaps in which
# no hand was found lasted a quarter second or less (median 0.15 s).
FOLLOW_GAP_S = 0.25
# With several hands in view, the hand doing the test is distinguished from a hand
# that rests or steadies the apparatus by how far it travels: its path, while it
# was followed, must span at least this many palm lengths ...
MOVER_SPAN = 1.0
# ... and this many times what any other hand in the same picture spans. In the demo
# recordings the hand doing the test, when alone in the picture, spanned at least a
# palm length in 96 to 100% of the frames (median 2.6 to 6.4 in the six camera
# views); where another hand was beside it, that one spanned at most 0.66, and the
# hand doing the test at least 6 times as much.
MOVER_MARGIN = 2.0


def _hands_in_frame(det: Detections2D, k: int) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """The distinct hands in frame ``k``: keypoints (21, 2), weights (21,) and palm length of each.

    Where two models both found a hand, a joint counts fully if they agree to within
    MODELS_AGREE_WITHIN and is dropped if they do not; a joint found by one model
    only counts half.
    """
    found = []
    for model in det.models:
        kp = det.keypoints[model][k]
        found.extend(kp[np.isfinite(kp).all(axis=(1, 2))])
    groups: list[list[np.ndarray]] = []
    for hand in found:
        size = np.linalg.norm(hand[9] - hand[0])
        same = next((g for g in groups if np.linalg.norm(g[0].mean(axis=0) - hand.mean(axis=0)) <= SAME_HAND * size), None)
        if same is None:
            groups.append([hand])
        else:
            same.append(hand)
    hands = []
    for group in groups:
        stack = np.asarray(group, dtype=float)
        size = float(np.linalg.norm(stack[:, 9] - stack[:, 0], axis=1).mean())
        if size <= 0:
            continue
        if len(stack) == 1:
            hands.append((stack[0], np.full(21, 0.5), size))
        else:
            apart = np.linalg.norm(stack[:, None] - stack[None, :], axis=3).max(axis=(0, 1))
            hands.append((stack.mean(axis=0), np.where(apart < MODELS_AGREE_WITHIN * size, 1.0, 0.0), size))
    return hands


def _spans(time: np.ndarray, seen: list[list[tuple[np.ndarray, np.ndarray, float]]]) -> list[list[float]]:
    """For every hand of every frame, how far the hand traveled while it was followed, in palm lengths.

    Hands are followed from frame to frame by their place in the picture. Where it
    is not clear which hand is which (two hands near one another, a hand lost for a
    while), following stops and starts again, so one hand's track is never continued
    by another. The span is the diagonal of the box around the path of its center.
    """
    # Time between analyzed frames: one frame period, or more when frames are skipped.
    step = float(np.median(np.diff(time))) if len(time) > 1 else 0.0
    tracks: list[dict] = []  # each: last frame, last center, corners of the box, sizes, and the hands (frame, slot) it holds
    active: list[int] = []
    for k, hands in enumerate(seen):
        active = [t for t in active if time[k] - time[tracks[t]["last"]] <= FOLLOW_GAP_S]
        centers = [hand.mean(axis=0) for hand, _, _ in hands]
        near = [[t for t in active if np.linalg.norm(center - tracks[t]["center"]) <= FOLLOW_SPEED * step * size]
                for center, (_, _, size) in zip(centers, hands)]
        wanted = [t for tracks_near in near for t in tracks_near]
        for i, (center, (_, _, size)) in enumerate(zip(centers, hands)):
            plain = len(near[i]) == 1 and wanted.count(near[i][0]) == 1
            if plain:
                track = tracks[near[i][0]]
            else:
                track = {"low": center, "high": center, "sizes": [], "hands": []}
                tracks.append(track)
                active.append(len(tracks) - 1)
            track.update(last=k, center=center, low=np.minimum(track["low"], center), high=np.maximum(track["high"], center))
            track["sizes"].append(size)
            track["hands"].append((k, i))
        # A track that several hands could continue, or that shares a hand with
        # another track, is not continued.
        active = [t for t in active if tracks[t]["last"] == k or wanted.count(t) == 0]

    spans = [[0.0] * len(hands) for hands in seen]
    for track in tracks:
        span = float(np.linalg.norm(track["high"] - track["low"]) / np.median(track["sizes"]))
        for k, i in track["hands"]:
            spans[k][i] = span
    return spans


def one_hand_keypoints(det: Detections2D) -> tuple[np.ndarray, np.ndarray]:
    """One hand per frame for relating the cameras: the hand that does the test.

    Returns ``(keypoints, weights)`` of shape (frames, 21, 2) and (frames, 21). Both
    cameras must be looking at the same hand, so a frame is used only when it is
    clear which hand that is. A second hand is often in the picture throughout: the
    patient's other hand steadying the apparatus or resting on the table, or the
    examiner's. The hand doing the test is the one that travels; a frame is used
    when exactly one such hand is in it and no other hand in it comes close to it in
    how far it moves. In a recording in which no hand travels, a frame is used
    when it shows a single hand.
    """
    n = len(det.time)
    seen = [_hands_in_frame(det, k) for k in range(n)]
    spans = _spans(det.time, seen)
    anyone_moves = any(span >= MOVER_SPAN for frame in spans for span in frame)
    keypoints = np.full((n, 21, 2), np.nan)
    weights = np.zeros((n, 21))
    for k, hands in enumerate(seen):
        if not hands:
            continue
        if anyone_moves:
            movers = [i for i, span in enumerate(spans[k]) if span >= MOVER_SPAN]
            if len(movers) != 1 or any(MOVER_MARGIN * span > spans[k][movers[0]] for i, span in enumerate(spans[k]) if i != movers[0]):
                continue
            chosen = movers[0]
        elif len(hands) == 1:
            chosen = 0
        else:
            continue
        keypoints[k], weights[k] = hands[chosen][0], hands[chosen][1]
    return keypoints, weights


def interpolate_to(times: np.ndarray, src_times: np.ndarray, values: np.ndarray, max_gap_s: float) -> np.ndarray:
    """Linearly interpolate per-frame values (frames, ...) onto ``times``.

    The two cameras expose at unrelated instants, up to half a frame apart; a hand
    moving at 1 m/s travels 8 mm in that time. Interpolating one camera's keypoints
    to the other's frame times removes most of that error. Nothing is interpolated
    across a gap longer than ``max_gap_s`` or beyond the ends of the source.
    """
    j = np.clip(np.searchsorted(src_times, times), 1, len(src_times) - 1)
    t0, t1 = src_times[j - 1], src_times[j]
    frac = ((times - t0) / (t1 - t0)).reshape((-1,) + (1,) * (values.ndim - 1))
    out = values[j - 1] * (1.0 - frac) + values[j] * frac
    bad = (times < src_times[0]) | (times > src_times[-1]) | ((t1 - t0) > max_gap_s)
    out[bad] = np.nan
    return out


def lift_with_depth(camera: Camera, frames: np.ndarray, keypoints: np.ndarray, unreadable: set[int]) -> np.ndarray:
    """Depth seen at each keypoint: (frames, 21) in meters, NaN where unknown.

    Depth is read on a small grid around the keypoint and the 30th percentile is
    kept. A window on a finger also catches the table behind it; taking a low
    percentile favors the nearer surface, which is the hand. A depth frame that
    cannot be read leaves its row unknown and is added to ``unreadable``.
    """
    grid = np.stack(np.meshgrid(np.arange(-4, 5, 2), np.arange(-4, 5, 2)), axis=-1).reshape(-1, 2)
    z = np.full(keypoints.shape[:2], np.nan)
    for k, i in enumerate(frames):
        if not np.isfinite(keypoints[k]).any():
            continue
        j, _ = camera.depth_index_at(float(camera.color_time[int(i)]))
        image = _depth_image(camera, j, unreadable)
        if image is None:
            continue
        samples = camera.calibration.depth_at_color_pixels(image, keypoints[k][:, None, :] + grid[None])
        enough = np.isfinite(samples).sum(axis=1) >= 8
        with missing_is_fine():
            z[k] = np.where(enough, np.nanpercentile(samples, 30, axis=1), np.nan)
    return z


# The search for a first relation places the palm joints on the table with each
# camera's own depth. When the relation is right, a joint's two positions agree to
# within this distance: each camera reads the skin on its own side of the hand,
# about 8 mm in front of the joint, and depth is noisy. At the solution on the demo
# recordings they agreed to 18 to 26 mm at the median, 57 to 78% of them to 30 mm.
START_AGREE_M = 0.03
# A first relation is accepted only when more palm joints agree with it than two
# frames hold (2 x 5): the two joints that set it, and the rest of the palm in their
# own frames, can agree with it whether it is right or not.
START_CONFIRMED_BY = 2 * len(PALM)


@dataclass
class PairSolution:
    """Result of relating one camera to the reference camera."""

    other_from_reference: Rigid
    time_offset_s: float
    report: dict


def _planar(yaw: float, tx: float, ty: float) -> Rigid:
    c, s = np.cos(yaw), np.sin(yaw)
    return Rigid(np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]), np.array([tx, ty, 0.0]))


def _fit_2d(P: np.ndarray, Q: np.ndarray) -> tuple[float, np.ndarray]:
    """Rotation angle and shift that best map 2D points P onto Q."""
    cp, cq = P.mean(axis=0), Q.mean(axis=0)
    H = (P - cp).T @ (Q - cq)
    yaw = np.arctan2(H[0, 1] - H[1, 0], H[0, 0] + H[1, 1])
    c, s = np.cos(yaw), np.sin(yaw)
    return yaw, cq - np.array([[c, -s], [s, c]]) @ cp


class _PairProblem:
    """Hand keypoints seen by two cameras at common instants, ready for fitting."""

    def __init__(self, intr_a: Intrinsics, intr_b: Intrinsics, table_a: Rigid, table_b: Rigid,
                 uv_a: np.ndarray, uv_b: np.ndarray, weight: np.ndarray, z_a: np.ndarray, z_b: np.ndarray, block: np.ndarray):
        self.intr_a, self.intr_b, self.table_a, self.table_b = intr_a, intr_b, table_a, table_b
        self.uv_a, self.uv_b, self.weight, self.z_a, self.z_b, self.block = uv_a, uv_b, weight, z_a, z_b, block
        self.rays_a, self.rays_b = intr_a.rays(uv_a), intr_b.rays(uv_b)
        # Depth readings taken to belong to their joint; narrowed after a first fit.
        self.depth_ok_a, self.depth_ok_b = np.isfinite(z_a), np.isfinite(z_b)
        self.skin_to_joint_m = SKIN_TO_JOINT_PER_PALM * self._palm_length()

    def _palm_length(self) -> float:
        """Wrist to middle knuckle in meters, as each camera's own depth measures it."""
        lengths = []
        for rays, z in ((self.rays_a, self.z_a), (self.rays_b, self.z_b)):
            points = (rays * z[:, None]).reshape(-1, 21, 3)
            lengths.append(np.linalg.norm(points[:, 9] - points[:, 0], axis=1))
        lengths = np.concatenate(lengths)
        lengths = lengths[np.isfinite(lengths)]
        # Without depth (as when only the time offset is being searched) the value
        # is not used; 0.07 m, an adult palm, merely keeps it finite.
        return float(np.median(lengths)) if len(lengths) else 0.07

    def transform(self, x: np.ndarray) -> Rigid:
        """Camera-B-from-camera-A for planar parameters (yaw, tx, ty)."""
        return self.table_b.inverse().compose(_planar(*x)).compose(self.table_a)

    def triangulate(self, T: Rigid, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Points in A's frame, and the distance by which the two rays miss each other."""
        center_b = T.inverse().t
        origins = np.stack([np.zeros((rows.sum(), 3)), np.broadcast_to(center_b, (rows.sum(), 3))])
        directions = np.stack([self.rays_a[rows], T.inverse().rotate(self.rays_b[rows])])
        points, rms = closest_point_to_rays(origins, directions)
        return points, 2.0 * rms  # two rays: the gap is twice the distance to either

    def residuals(self, x: np.ndarray, rows: np.ndarray) -> np.ndarray:
        T = self.transform(x)
        X, _ = self.triangulate(T, rows)
        Xb = T.apply(X)
        w = self.weight[rows][:, None]
        reproj_a = (self.intr_a.project(X) - self.uv_a[rows]) * w
        reproj_b = (self.intr_b.project(Xb) - self.uv_b[rows]) * w
        # Metric anchor. The keypoints alone leave the distance between the cameras
        # nearly free (in tests it wandered by decimeters); each camera's own depth
        # reading at the joints pins it. 6 mm of depth disagreement costs as much as
        # one pixel, because the readings are noisier than the keypoints.
        depth_a = np.where(self.depth_ok_a[rows], (X[:, 2] - self.z_a[rows] - self.skin_to_joint_m) / 0.006, 0.0)
        depth_b = np.where(self.depth_ok_b[rows], (Xb[:, 2] - self.z_b[rows] - self.skin_to_joint_m) / 0.006, 0.0)
        return np.nan_to_num(np.concatenate([reproj_a.ravel(), reproj_b.ravel(), depth_a, depth_b]))

    def keep_plausible_depth(self, x: np.ndarray) -> None:
        """Leave out depth readings that the fitted geometry shows to be off their joint.

        Two tests. A reading far from where the joint was triangulated belongs to
        something else (an object in front, or the table behind). And a joint that
        another part of the same hand hides from a camera cannot have been measured
        by that camera's depth sensor: seen edge on, most readings of a hand land on
        the nearest finger, a centimeter or two in front of the joints behind it,
        which would otherwise pull the camera toward the hand.
        """
        T = self.transform(x)
        everything = np.ones(len(self.weight), dtype=bool)
        in_a, _ = self.triangulate(T, everything)
        in_b = T.apply(in_a)
        for name, points, z, intr in (("depth_ok_a", in_a, self.z_a, self.intr_a), ("depth_ok_b", in_b, self.z_b, self.intr_b)):
            with np.errstate(invalid="ignore"):
                near_joint = np.abs(points[:, 2] - z - self.skin_to_joint_m) < DEPTH_OUTLIER_M
            setattr(self, name, near_joint & ~self._hidden_by_own_hand(points, intr))

    def _hidden_by_own_hand(self, points: np.ndarray, intr: Intrinsics) -> np.ndarray:
        """For each joint, whether another part of the same hand lies in front of it for this camera.

        The hand's volume is approximated by points along its bones (the joints and
        three points in between), each about one skin-to-joint distance thick.
        """
        hands = points.reshape(-1, 21, 3)
        along = [hands[:, a] + f * (hands[:, b] - hands[:, a]) for a, b in BONES for f in (0.25, 0.5, 0.75)]
        body = np.concatenate([hands, np.stack(along, axis=1)], axis=1)  # (frames, 81, 3)
        pixel_joint, pixel_body = intr.project(hands), intr.project(body)
        with np.errstate(invalid="ignore"):
            apart_px = np.linalg.norm(pixel_joint[:, :, None, :] - pixel_body[:, None, :, :], axis=-1)
            nearer_m = hands[:, :, None, 2] - body[:, None, :, 2]
            # Width on the image of the flesh around a joint, at that joint's range.
            reach_px = (1.5 * self.skin_to_joint_m * intr.fx / hands[:, :, 2])[:, :, None]
            hidden = (apart_px < reach_px) & (nearer_m > self.skin_to_joint_m)
        return hidden.any(axis=2).ravel()

    def reprojection(self, x: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return self.reprojection_of(self.transform(x), rows)

    def reprojection_of(self, T: Rigid, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Pixel error in each camera, ray gap and 3D points for a given camera-B-from-camera-A.

        A point that lands at or behind a camera cannot be projected into it (a
        keypoint far off in one view does that). Its error is counted as infinite.
        A few such points do not move the median of the errors, like any other
        outlying keypoint; the median rises only when many points miss.
        """
        X, gap = self.triangulate(T, rows)
        err_a = np.linalg.norm(self.intr_a.project(X) - self.uv_a[rows], axis=1)
        err_b = np.linalg.norm(self.intr_b.project(T.apply(X)) - self.uv_b[rows], axis=1)
        return np.where(np.isfinite(err_a), err_a, np.inf), np.where(np.isfinite(err_b), err_b, np.inf), gap, X

    def initial_guess(self) -> np.ndarray | None:
        """Yaw and shift from depth-lifted palm points dropped onto the table.

        Each camera places the palm in its own table frame using its own depth. Two
        point pairs fix a 2D rotation and shift; a random-sample search finds the
        pair that the most other points agree with.
        """
        palm = np.isin(np.tile(np.arange(21), len(self.uv_a) // 21), PALM)
        ok = palm & np.isfinite(self.z_a) & np.isfinite(self.z_b) & (self.weight > 0)
        if ok.sum() <= START_CONFIRMED_BY:
            return None
        Pa = self.table_a.apply(self.rays_a[ok] * self.z_a[ok, None])[:, :2]
        Pb = self.table_b.apply(self.rays_b[ok] * self.z_b[ok, None])[:, :2]
        rng = np.random.default_rng(0)
        best_count, best = -1, None
        for _ in range(800):
            pick = rng.choice(len(Pa), 2, replace=False)
            if np.linalg.norm(Pa[pick[0]] - Pa[pick[1]]) < 0.05:
                continue  # two points this close cannot fix the rotation
            yaw, shift = _fit_2d(Pa[pick], Pb[pick])
            c, s = np.cos(yaw), np.sin(yaw)
            inliers = np.linalg.norm(Pa @ np.array([[c, -s], [s, c]]).T + shift - Pb, axis=1) < START_AGREE_M
            if inliers.sum() > best_count:
                best_count, best = int(inliers.sum()), inliers
        if best is None or best_count <= START_CONFIRMED_BY:
            return None
        yaw, shift = _fit_2d(Pa[best], Pb[best])
        return np.array([yaw, shift[0], shift[1]])

    def solve(self, x0: np.ndarray, rows: np.ndarray) -> np.ndarray:
        # soft_l1 with a 2 px scale: errors of a pixel or two count in full, a
        # keypoint that is 20 px off (a finger confused with its neighbor) barely.
        return least_squares(self.residuals, x0, args=(rows,), loss="soft_l1", f_scale=2.0).x

    def fit(self, x0: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Solve, drop the depth readings the solution shows to be off their joint, solve again."""
        x = self.solve(x0, rows)
        self.keep_plausible_depth(x)
        return self.solve(x, rows)


def _build_problem(cam_a: Camera, cam_b: Camera, det_a: Detections2D, det_b: Detections2D, table_a: Rigid, table_b: Rigid,
                   shift_s: float, max_frames: int, unreadable: dict[str, set[int]] | None) -> _PairProblem | None:
    """The hand both cameras saw, at camera A's instants, assuming B's clock reads ``shift_s`` later.

    Each camera's depth at the joints is read only when ``unreadable`` is given; it
    collects, per camera serial, the depth frames that could not be read. The
    search for the time offset and the check of a borrowed relation work from the
    keypoints alone.
    """
    kp_a, w_a = one_hand_keypoints(det_a)
    kp_b, w_b = one_hand_keypoints(det_b)
    period = float(np.median(np.diff(det_b.time)))
    kp_b_at_a = interpolate_to(det_a.time + shift_s, det_b.time, kp_b, max_gap_s=2.5 * period)
    w_b_at_a = np.nan_to_num(interpolate_to(det_a.time + shift_s, det_b.time, w_b, max_gap_s=2.5 * period))
    weight = np.minimum(w_a, w_b_at_a)
    weight[~(np.isfinite(kp_a).all(-1) & np.isfinite(kp_b_at_a).all(-1))] = 0.0
    frames = np.nonzero((weight > 0).sum(axis=1) >= 8)[0]
    if len(frames) < 20:
        return None
    if len(frames) > max_frames:
        frames = frames[np.linspace(0, len(frames) - 1, max_frames).astype(int)]

    if unreadable is not None:
        z_a = lift_with_depth(cam_a, det_a.frame[frames], kp_a[frames], unreadable[cam_a.serial])
        # Depth for camera B is read at B's own nearest frame, with B's own keypoints.
        # Depth is not interpolated, so it can be up to half of B's frame period from
        # the instant. With depth taken a whole period off instead, camera B moved by
        # at most 2.1 mm on the demo recordings, within the fit's own repeatability
        # (its two hold-out halves differed by 2.1 to 3.1 mm).
        want = det_a.time[frames] + shift_s
        j = np.clip(np.searchsorted(det_b.time, want), 1, len(det_b.time) - 1)
        nearest_b = np.where(want - det_b.time[j - 1] <= det_b.time[j] - want, j - 1, j)
        z_b = lift_with_depth(cam_b, det_b.frame[nearest_b], kp_b[nearest_b], unreadable[cam_b.serial])
    else:
        z_a = z_b = np.full((len(frames), 21), np.nan)
    # Alternate two-second blocks go to the two halves used for the hold-out check,
    # so that neighboring (nearly identical) frames do not land on both sides.
    block = np.repeat((det_a.time[frames] // 2.0).astype(int) % 2, 21)
    return _PairProblem(
        cam_a.calibration.color, cam_b.calibration.color, table_a, table_b,
        kp_a[frames].reshape(-1, 2), kp_b_at_a[frames].reshape(-1, 2), weight[frames].ravel(),
        z_a.ravel(), z_b.ravel(), block,
    )


# The time offset found by the search below is trusted only if the misfit rises
# away from its minimum by more than this factor. With the hand held still the curve
# is flat but for noise, which varied it by up to 11% on a simulated recording with
# a pixel of detector noise; on the three demo recordings it rose by a factor of 1.5
# to 9.
OFFSET_CLEAR_RISE = 1.15


def calibrate_pair(cam_a: Camera, cam_b: Camera, det_a: Detections2D, det_b: Detections2D, plane_a: Plane, plane_b: Plane,
                   *, unreadable: dict[str, set[int]], clock_shared: bool, max_frames: int = 400) -> PairSolution | None:
    """Relate camera B to reference camera A from the hand both of them see.

    Returns None when the two cameras never see a single hand at the same time often
    enough to solve for anything; the caller then falls back to one camera.
    ``unreadable`` collects, per camera serial, the depth frames that could not be read.
    """
    table_a, table_b = table_from_camera(plane_a), table_from_camera(plane_b)
    problem = _build_problem(cam_a, cam_b, det_a, det_b, table_a, table_b, 0.0, max_frames, unreadable)
    if problem is None:
        return None
    usable = problem.weight > 0
    x0 = problem.initial_guess()
    if x0 is None:
        return None
    x = problem.fit(x0, usable)

    # Residual time offset between the cameras. Timestamps are taken when a frame
    # reaches the computer, so a constant difference in delivery delay shows up as
    # one camera lagging the other. If the hand moved, the misfit of the two views
    # is smallest at the true offset.
    def misfit(shift_s: float) -> float:
        p = _build_problem(cam_a, cam_b, det_a, det_b, table_a, table_b, shift_s, 200, None)
        if p is None:
            return np.inf
        ea, eb, _, _ = p.reprojection(x, p.weight > 0)
        return float(np.median(np.concatenate([ea, eb])))

    def refit(shift_s: float) -> bool:
        nonlocal problem, usable, x
        shifted = _build_problem(cam_a, cam_b, det_a, det_b, table_a, table_b, shift_s, max_frames, unreadable)
        guess = shifted.initial_guess() if shifted is not None else None
        if guess is None:
            return False
        problem, usable = shifted, shifted.weight > 0
        x = problem.fit(guess, usable)
        return True

    offset_s, offset_note = 0.0, "cameras share a clock; no measurable offset"
    if not clock_shared:
        # Each camera counts from its own start, so they may be a second apart. A
        # first wide search finds roughly where they line up; the geometry fitted
        # on misaligned views is poor, so it is fitted again there before the
        # fine search below.
        wide = np.arange(-1.0, 1.0 + 1e-9, 0.05)
        rough = float(wide[int(np.argmin([misfit(float(v)) for v in wide]))])
        if refit(rough):
            offset_s = rough
    shifts = offset_s + np.arange(-0.06, 0.06 + 1e-9, 0.01)
    costs = np.array([misfit(float(v)) for v in shifts])
    best = int(np.argmin(costs))
    # Only trust the minimum if the misfit clearly rises away from it. A hand that
    # hardly moved gives a flat curve, from which no offset can be read.
    if np.isfinite(costs[best]) and 0 < best < len(shifts) - 1 and costs.max(initial=0, where=np.isfinite(costs)) > OFFSET_CLEAR_RISE * costs[best]:
        a, b, c = costs[best - 1], costs[best], costs[best + 1]
        curvature = a - 2 * b + c
        # A parabola through the minimum and its neighbors places it between the
        # steps; where a neighbor has no misfit (too few frames at that offset) the
        # step itself is kept.
        fine = float(shifts[best] + (0.5 * (a - c) / curvature * (shifts[1] - shifts[0]) if np.isfinite(curvature) and curvature > 0 else 0.0))
        offset_note = "estimated from hand motion"
        # Below 4 ms (a quarter of a frame) the estimate is within its own noise.
        if abs(fine - offset_s) > 0.004 and refit(fine):
            offset_s = fine
    elif not clock_shared:
        offset_note = "could not be estimated: the hand moved too little while both cameras saw it"

    # Hold-out check: fit on half the time blocks, measure on the other half, both
    # ways round. The two half-fits also show how repeatable the answer is.
    half = [usable & (problem.block == h) for h in (0, 1)]
    held_out, split_angle, split_shift = [], np.nan, np.nan
    if min(h.sum() for h in half) >= 100:
        fits = [problem.solve(x, h) for h in half]
        for fit, other in zip(fits, half[::-1]):
            ea, eb, _, _ = problem.reprojection(fit, other)
            held_out.append(np.concatenate([ea, eb]))
        Ta, Tb = problem.transform(fits[0]), problem.transform(fits[1])
        split_angle = Ta.angle_to(Tb)
        split_shift = float(np.linalg.norm(Ta.t - Tb.t) * 1000.0)

    err_a, err_b, gap, X = problem.reprojection(x, usable)
    T = problem.transform(x)
    on_table = table_a.apply(X)
    depth_a = (X[:, 2] - problem.z_a[usable]) * 1000.0
    depth_b = (T.apply(X)[:, 2] - problem.z_b[usable]) * 1000.0
    frames_used = int(usable.reshape(-1, 21).any(axis=1).sum())
    report = {
        "method": "hand keypoints on a shared table plane",
        "frames": frames_used,
        "keypoint_pairs": int(usable.sum()),
        "reprojection_px": float(np.median(np.concatenate([err_a, err_b]))),
        "reprojection_px_p90": float(np.percentile(np.concatenate([err_a, err_b]), 90)),
        "held_out_reprojection_px": float(np.median(np.concatenate(held_out))) if held_out else None,
        "split_angle_deg": None if np.isnan(split_angle) else float(split_angle),
        "split_shift_mm": None if np.isnan(split_shift) else float(split_shift),
        "ray_gap_mm": float(np.nanmedian(gap) * 1000.0),
        "ray_gap_mm_p90": float(np.nanpercentile(gap, 90) * 1000.0),
        # Triangulated depth minus the depth sensor's reading, per camera. A joint
        # center sits a little behind the skin, so small positive values are expected.
        "depth_agreement_mm": [float(np.nanmedian(depth_a)), float(np.nanmedian(depth_b))],
        "skin_to_joint_mm": float(problem.skin_to_joint_m * 1000.0),
        # How much of the table the hand covered while both cameras saw it. A
        # calibration is only checked where the hand has been.
        "coverage_cm": _extent_cm(on_table[:, :2]),
        "baseline_m": float(np.linalg.norm(T.t)),
        "angle_between_cameras_deg": float(np.degrees(np.arccos(np.clip(T.R[2, 2], -1.0, 1.0)))),
        "time_offset_ms": offset_s * 1000.0,
        "time_offset_note": offset_note,
    }
    # Graded on the values as computed, where an error too large to compute fails;
    # stored with None for each value that is not a finite number.
    report["grade"] = grade(report)
    return PairSolution(T, offset_s, {key: _finite_or_none(value) for key, value in report.items()})


def _extent_cm(xy: np.ndarray) -> list[float]:
    """Length and width in centimeters of the part of the table covered by points (N, 2), between their 2nd and 98th
    percentiles.

    Length runs along the direction in which the points spread most and width at
    right angles to it, as in ``measures.workspace_extent``, so that the figures do
    not depend on the directions of the table frame, which the reference camera
    sets. NaN, which the report stores as None, when no point is known.
    """
    xy = xy[np.isfinite(xy).all(axis=1)]
    if len(xy) == 0:
        return [float("nan"), float("nan")]
    centered = xy - xy.mean(axis=0)
    # The eigenvectors of the scatter, that of the smaller spread first.
    _, directions = np.linalg.eigh(centered.T @ centered)
    low, high = np.percentile(centered @ directions, [2, 98], axis=0)
    return [float((high[1] - low[1]) * 100.0), float((high[0] - low[0]) * 100.0)]


def _finite_or_none(value):
    """A report value, or each value of a list, with None in place of NaN and infinity."""
    if isinstance(value, list):
        return [_finite_or_none(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def check_relation(cam_a: Camera, cam_b: Camera, det_a: Detections2D, det_b: Detections2D, plane_a: Plane, plane_b: Plane,
                   other_from_reference: Rigid, time_offset_s: float = 0.0) -> tuple[float, int] | None:
    """How well a given relation between two cameras fits what they saw of the hand.

    Returns the median reprojection error in pixels and the number of frames it
    rests on, or None when the cameras saw a single hand at the same time in fewer
    than 20 frames.
    The error is infinite when the relation puts most of the hand behind a
    camera. Used to test a relation that was measured in another recording before
    it is trusted in this one.
    """
    problem = _build_problem(cam_a, cam_b, det_a, det_b, table_from_camera(plane_a), table_from_camera(plane_b),
                             time_offset_s, 200, None)
    if problem is None:
        return None
    usable = problem.weight > 0
    err_a, err_b, _, _ = problem.reprojection_of(other_from_reference, usable)
    return float(np.median(np.concatenate([err_a, err_b]))), int(usable.reshape(-1, 21).any(axis=1).sum())


def grade(report: dict) -> str:
    """'good', 'fair' or 'poor', from hold-out error, repeatability and amount of data.

    A missing reprojection error (None: none could be computed) is "poor".
    """
    checked = report.get("held_out_reprojection_px") is not None
    reprojection = report["held_out_reprojection_px"] if checked else report.get("reprojection_px")
    if reprojection is None:
        return "poor"
    for name, limit in (("good", GOOD), ("fair", FAIR)):
        if (
            reprojection <= limit["reprojection_px"]
            and report["frames"] >= limit["frames"]
            and (report.get("split_angle_deg") is None or report["split_angle_deg"] <= limit["split_angle_deg"])
            and (report.get("split_shift_mm") is None or report["split_shift_mm"] <= limit["split_shift_mm"])
            # Without a hold-out check the best that can be said is "fair".
            and (name == "fair" or checked)
        ):
            return name
    return "poor"


@dataclass
class RigCalibration:
    """Pose of every camera in the world (table) frame for one recording."""

    reference: str
    world_from_camera: dict[str, Rigid]
    table_plane: dict[str, Plane]  # each camera's own measurement, in its own frame
    time_offset_s: dict[str, float] = field(default_factory=dict)  # add to a camera's times
    reports: dict[str, dict] = field(default_factory=dict)
    plane_reports: dict[str, dict] = field(default_factory=dict)
    # Cameras that could not be related to the reference. Their images are still
    # shown, but they contribute nothing to 3D.
    unlinked: list[str] = field(default_factory=list)
    # Per camera, the depth frames read for the calibration whose files could not
    # be decoded; they were left out.
    unreadable_depth: dict[str, list[int]] = field(default_factory=dict)

    @property
    def linked(self) -> list[str]:
        return [s for s in self.world_from_camera if s not in self.unlinked]

    @property
    def grade(self) -> str:
        """Overall grade: 'single' with one usable camera, else the worst pair grade."""
        if len(self.linked) < 2:
            return "single"
        grades = [r["grade"] for s, r in self.reports.items() if s in self.linked]
        return min(grades, key=["poor", "fair", "good"].index) if grades else "single"

    def to_dict(self) -> dict:
        return {
            "reference": self.reference,
            "world_from_camera": {s: T.to_dict() for s, T in self.world_from_camera.items()},
            "table_plane": {s: p.to_dict() for s, p in self.table_plane.items()},
            "time_offset_s": self.time_offset_s,
            "reports": self.reports,
            "plane_reports": self.plane_reports,
            "unlinked": self.unlinked,
            "unreadable_depth": self.unreadable_depth,
            "grade": self.grade,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "RigCalibration":
        return cls(
            reference=d["reference"],
            world_from_camera={s: Rigid.from_dict(T) for s, T in d["world_from_camera"].items()},
            table_plane={s: Plane.from_dict(p) for s, p in d["table_plane"].items()},
            time_offset_s={s: float(v) for s, v in d.get("time_offset_s", {}).items()},
            reports=d.get("reports", {}),
            plane_reports=d.get("plane_reports", {}),
            unlinked=list(d.get("unlinked", [])),
            unreadable_depth={s: list(v) for s, v in d.get("unreadable_depth", {}).items()},
        )

    def save(self, path: Path) -> None:
        write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> "RigCalibration":
        return cls.from_dict(json.loads(path.read_text()))


def calibrate_rig(cameras: dict[str, Camera], detections: dict[str, Detections2D], *,
                  clock_shared: bool = True, reference: str | None = None, marker_scale: float = 1.0) -> RigCalibration:
    """Calibrate every camera of a recording against a reference camera.

    The reference is ``reference`` if that is one of the cameras, else the camera
    whose serial number sorts first, so that recordings made with the same rig share
    the same world frame convention. A camera for which no relation was found is
    listed as unlinked and gets its own table frame, so its depth still yields
    positions above the table, only not in the common frame. A camera whose relation
    is graded "poor" is listed as unlinked too, but keeps the pose that relation
    gives it. Which camera then carries the recording alone is decided by
    ``keep_one_camera``, once any relation borrowed from another recording has been
    tried.

    If the printed marker board (``geometry.markers``) was in view of both cameras
    during the recording and the relation found from it is not graded "poor", the
    cameras are related through it, and how far the relation found from the hand
    lies from it is kept in the report as an independent check (``hand_check``).
    """
    unreadable: dict[str, set[int]] = {serial: set() for serial in cameras}
    planes, plane_reports = {}, {}
    for serial, camera in cameras.items():
        planes[serial], plane_reports[serial] = estimate_table_plane(camera, detections.get(serial), unreadable[serial])

    if reference not in cameras:
        reference = sorted(cameras)[0]
    rig = RigCalibration(
        reference=reference,
        world_from_camera={reference: table_from_camera(planes[reference])},
        table_plane=planes,
        time_offset_s={reference: 0.0},
        plane_reports=plane_reports,
    )
    for serial, camera in cameras.items():
        if serial == reference:
            continue
        solution = calibrate_pair(cameras[reference], camera, detections[reference], detections[serial],
                                  planes[reference], planes[serial], unreadable=unreadable, clock_shared=clock_shared)
        offset = solution.time_offset_s if solution else 0.0
        by_board = relate_cameras_by_board(cameras[reference], camera, time_offset_b=-offset, scale=marker_scale)
        if by_board is not None and by_board[1]["grade"] != "poor":
            relation, report = by_board
            if solution is not None:
                report["hand_check"] = {
                    "angle_deg": float(relation.angle_to(solution.other_from_reference)),
                    "shift_mm": float(np.linalg.norm(relation.t - solution.other_from_reference.t) * 1000.0),
                }
                report["time_offset_ms"] = solution.report["time_offset_ms"]
                report["time_offset_note"] = solution.report["time_offset_note"]
            solution = PairSolution(relation, offset, report)
        if solution is None:
            rig.world_from_camera[serial] = table_from_camera(planes[serial])
            rig.time_offset_s[serial] = 0.0
            rig.unlinked.append(serial)
            rig.reports[serial] = {"grade": "poor", "method": "nothing both cameras saw", "frames": 0,
                                   "note": "The two cameras never saw the same single hand long enough to relate them."}
            continue
        rig.world_from_camera[serial] = rig.world_from_camera[reference].compose(solution.other_from_reference.inverse())
        # A positive offset means this camera's clock reads later than the reference
        # for the same instant; subtracting it puts both on the reference timeline.
        rig.time_offset_s[serial] = -solution.time_offset_s
        rig.reports[serial] = solution.report
        if solution.report["grade"] == "poor":
            rig.unlinked.append(serial)
    rig.unreadable_depth = {serial: sorted(frames) for serial, frames in unreadable.items() if frames}
    return rig


def hand_seconds(det: Detections2D) -> float:
    """For how long a camera saw a hand, in seconds: the analyzed frames in which any model found one, each counted as
    the time to the next analyzed frame."""
    if len(det.time) == 0:
        return 0.0
    found = np.zeros(len(det.time), dtype=bool)
    for model in det.models:
        found |= (det.scores[model] > 0).reshape(len(det.time), -1).any(axis=1)
    step = float(np.median(np.diff(det.time))) if len(det.time) > 1 else 0.0
    return float(found.sum() * step)


def keep_one_camera(rig: RigCalibration, detections: dict[str, Detections2D]) -> None:
    """Choose the camera that carries a recording alone when no other camera could be related to the reference.

    The reference is only a convention for the world frame and the clock; it says
    nothing about which camera saw the test best. Cameras are preferred in this
    order: one whose table the hand did not contradict (``confirmed_by_hand`` of
    ``plane.fit_table_plane`` is True or None) over one whose table may be a wall
    or the floor (False), then the one that saw a hand for longer (``hand_seconds``),
    then the reference. If the kept camera is not the reference, it becomes the
    reference: its table frame is the world frame and its clock the time base.
    Every other camera keeps its pose and clock offset relative to it,
    and the report of how the kept camera was related to the old reference is filed
    under the old reference. Every unlinked camera's report then records under
    "kept" which camera was kept, why ("table", "hand" or "reference", whichever
    decided between the two), and for how long each camera saw a hand. Nothing
    changes when two cameras are related, or with one camera.
    """
    if len(rig.linked) > 1 or len(rig.world_from_camera) < 2:
        return
    seconds = {serial: hand_seconds(detections[serial]) for serial in rig.world_from_camera}
    confirmed = {serial: (rig.plane_reports.get(serial) or {}).get("confirmed_by_hand") is not False for serial in rig.world_from_camera}
    ranked = sorted(rig.world_from_camera, key=lambda s: (confirmed[s], seconds[s], s == rig.reference), reverse=True)
    kept, runner_up = ranked[0], ranked[1]
    why = "table" if confirmed[kept] != confirmed[runner_up] else "hand" if seconds[kept] != seconds[runner_up] else "reference"
    old = rig.reference
    if kept != old:
        world = table_from_camera(rig.table_plane[kept])
        moved = world.compose(rig.world_from_camera[kept].inverse())
        rig.world_from_camera = {kept: world, **{s: moved.compose(T) for s, T in rig.world_from_camera.items() if s != kept}}
        shift = rig.time_offset_s.get(kept, 0.0)
        rig.time_offset_s = {s: rig.time_offset_s.get(s, 0.0) - shift for s in rig.world_from_camera}
        rig.unlinked = [old if s == kept else s for s in rig.unlinked]
        rig.reports = {(old if s == kept else s): report for s, report in rig.reports.items()}
        rig.reference = kept
    for serial in rig.unlinked:
        rig.reports.setdefault(serial, {})["kept"] = {"camera": kept, "why": why,
                                                      "hand_seconds": {s: round(seconds[s], 1) for s in rig.world_from_camera}}
