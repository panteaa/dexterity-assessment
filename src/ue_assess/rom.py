"""Range of motion: the angles of the tested hand's joints, sample by sample.

The angles come from two sources of very different quality:

* The finger and thumb angles, the spread of the fingers and the turn of the palm
  are worked out from the 21 points of the hand skeleton. Those points are joint
  positions that the hand models found in the pictures and that were then placed
  in space. An angle between two short bones magnifies their errors: a joint that
  is 5 mm off at the end of a 30 mm bone turns that bone by 10 degrees. With both
  cameras seeing the finger, expect errors of several degrees; with a finger
  hidden from a camera, or with one camera, more. These are not goniometer
  measurements; they are meant for following one patient from recording to recording.

* The two wrist angles need the forearm, which the skeleton does not have. Its
  direction is fitted to the depth pixels of the arm's surface just behind the
  wrist (``forearm_axis``). The camera sees skin or a sleeve there, from one side,
  so the wrist angles are estimates at best. Where the forearm is out of the
  picture, too short in it, or does not fit a straight limb, there is no value at
  all.

The direction of bending is defined relative to the palm: flexion is toward it.
Which face of the hand is the palm depends on whether it is a left or a right hand,
so the signed angles need the hand's side. The shape of the hand alone cannot
determine it (fingers bent backward on one hand are the mirror image of fingers
bent forward on the other; see ``pose.fuse.chirality``).

Everything here is geometry. How the angles are filtered, summarized and trusted is
in ``ue_assess.curves``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from ue_assess.geometry.camera import CameraCalibration, Rigid
from ue_assess.geometry.calibrate import RigCalibration
from ue_assess.io.recording import Camera, RecordingError
from ue_assess.numeric import missing_is_fine
from ue_assess.pose.hand_models import WRIST

# Knuckle, middle joint, end joint and tip of each finger in the skeleton.
FINGERS = {"index": (5, 6, 7, 8), "middle": (9, 10, 11, 12), "ring": (13, 14, 15, 16), "little": (17, 18, 19, 20)}
# The thumb's joint at the wrist, its knuckle, its end joint and its tip.
THUMB_BASE, THUMB_KNUCKLE, THUMB_END, THUMB_TIP = 1, 2, 3, 4
INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE = 5, 9, 17

# A bone that points along the axis an angle is measured about carries no information
# on that angle, so its component at right angles to the axis must be at least this
# share of its length. Half the length is the bone at 60 degrees to the plane it is
# measured in, where its own position error already turns it by twice as much.
MIN_SHARE_IN_PLANE = 0.5

# The palm is rigid, so its length (wrist to middle knuckle) does not change during a
# recording. Where the skeleton has it off its usual value by this share or more,
# the hand models assembled the hand wrongly (as happens with a wrist bent far back,
# seen from above), and no angle is read from that sample. A fifth of an adult's palm
# is 15 mm, the error beyond which a point counts as not located. (The palm's width
# cannot serve as this check: it changes as the hand cups, and one camera reads it
# short whenever the palm is edge-on to it, which would drop exactly the samples in
# which the palm is turned.)
PALM_LENGTH_WITHIN = 0.2

LIMITS = (" Worked out from the joint positions the hand models found in the pictures: expect errors of several degrees, more"
          " while the finger is hidden from a camera. Not a goniometer measurement.")
TOWARD_PALM = " Positive is bent toward the palm, negative bent backward."

# ---------------------------------------------------------------------------
# The forearm in a depth image. Lengths are in palm lengths (wrist to middle
# knuckle, about 7 cm in an adult and 5 cm in a six-year-old), so that the same
# part of the arm is used whatever the size of the hand: the forearm is about 3.5
# palm lengths long, elbow to wrist.
# ---------------------------------------------------------------------------

# The arm's surface is used from this far behind the wrist. Nearer to it are the
# wrist's own bumps and the heel of the hand, which turn with the hand.
NEAR_PALMS = 0.4
# ... to this far behind it, well short of the elbow.
FAR_PALMS = 2.8
# The surface is followed from the depth pixels within this distance of the wrist.
SEED_PALMS = 0.4
# Below this height a depth pixel is the table (its noise at the range the cameras
# work at is a few millimeters, and a forearm lying on the table is 4 cm thick and
# more). In meters, not palm lengths: it is the sensor's limit, not the arm's.
TABLE_CLEARANCE_M = 0.015
# Neighboring depth pixels more than this apart in depth are different surfaces.
# The arm's own surface, seen 10 degrees from end on at 1 m, steps 13 mm from
# pixel to pixel. Where the window is subsampled, the limit grows with the spacing
# of the pixels that are kept.
DEPTH_STEP_M = 0.02
# The window of the depth image that is examined is subsampled to about this many
# pixels a side: a hand close to the camera has more pixels than the fit needs.
WINDOW_PIXELS = 140
# With fewer surface points than this, no direction is fitted.
MIN_POINTS = 60
# The surface is cut into slices this long along the limb, and the forearm's line
# is fitted to their centers; a slice needs this many points.
SLICE_PALMS = 0.3
MIN_SLICE_POINTS = 12
MIN_SLICES = 4
# The slices must span at least this much of the arm.
MIN_LENGTH_PALMS = 1.2
# The centers of the slices of a straight limb lie on a line. Where they miss it by
# more than this (root mean square), an elbow, a fold of a sleeve or something the
# arm rests against is part of the surface.
STRAIGHT_PALMS = 0.15
# The surface of a forearm stays within this distance of the line through its
# slices' centers.
TUBE_PALMS = 0.6
# The line is started through the surface points this near the wrist.
START_PALMS = 1.2
# The line has to pass the wrist within this distance. It runs along the surface the
# camera sees, one to three centimeters from the wrist's center.
OFF_WRIST_PALMS = 0.6
# Two cameras see the forearm from different sides. Their two directions are
# averaged when they are within this angle of each other; farther apart, at least
# one of them is not the forearm and there is no telling which.
CAMERAS_AGREE_DEG = 20.0
# A depth image counts as taken at an instant when it was taken within this time of it.
DEPTH_AT_S = 0.05

# Bump whenever the fit's output changes, so that stored fits are recomputed (results.tested_forearm).
FIT_VERSION = 1

# How the fit of one instant ended.
FITTED, HAND_UNKNOWN, NO_DEPTH, OUT_OF_VIEW, TOO_LITTLE, NOT_STRAIGHT, OFF_WRIST, CAMERAS_DISAGREE = range(8)
# Why there is no forearm, for a clinician: each ends the sentence "... because".
WHY_NOT = {
    HAND_UNKNOWN: "the wrist or the middle knuckle was not located",
    NO_DEPTH: "the depth camera gave no reading there",
    OUT_OF_VIEW: "the wrist was outside the depth camera's picture",
    TOO_LITTLE: "too little of the forearm was in the picture, or it was hidden",
    NOT_STRAIGHT: "what was seen behind the wrist was not straight, as with a loose sleeve or the arm resting against something",
    OFF_WRIST: "the limb seen behind the wrist did not lead to the wrist",
    CAMERAS_DISAGREE: "the two cameras disagreed on where the forearm pointed",
}


def unit(vectors: np.ndarray) -> np.ndarray:
    """Vectors (..., 3) scaled to length one; NaN for a vector of no length."""
    with missing_is_fine():
        return vectors / np.linalg.norm(vectors, axis=-1, keepdims=True)


def dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(axis=-1)


def angle_between(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Angle in degrees between vectors (..., 3), from 0 to 180."""
    # From the cross and the dot product: the arc cosine of the dot product alone
    # loses half its digits near 0 and 180 degrees.
    return np.degrees(np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), dot(a, b)))


def bend(first: np.ndarray, second: np.ndarray, hinge: np.ndarray) -> np.ndarray:
    """Angle in degrees by which ``second`` is turned from ``first`` about the unit axis ``hinge``, all (..., 3).

    Both are first projected onto the plane at right angles to the hinge, so that a
    finger held to one side does not read as bent. NaN where either has less than
    MIN_SHARE_IN_PLANE of its length in that plane.
    """
    flat_first = first - dot(first, hinge)[..., None] * hinge
    flat_second = second - dot(second, hinge)[..., None] * hinge
    with missing_is_fine():
        angle = np.degrees(np.arctan2(dot(np.cross(flat_first, flat_second), hinge), dot(flat_first, flat_second)))
        too_steep = ((np.linalg.norm(flat_first, axis=-1) < MIN_SHARE_IN_PLANE * np.linalg.norm(first, axis=-1))
                     | (np.linalg.norm(flat_second, axis=-1) < MIN_SHARE_IN_PLANE * np.linalg.norm(second, axis=-1)))
    return np.where(too_steep, np.nan, angle)


def palm_axes(xyz: np.ndarray, side: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The hand's own directions at each instant of ``xyz`` (T, 21, 3): toward the fingers, toward the thumb's side,
    and out of the palm, each (T, 3) of length one.

    Toward the fingers is from the wrist to the middle knuckle, the line of the
    third metacarpal, which is what wrist angles are measured against (Wu et al.,
    J Biomech 2005). Toward the thumb's side is from the little finger's knuckle to
    the index finger's, at right angles to the first. Out of the palm is at right
    angles to both; which of the two ways it points depends on ``side`` ("left" or
    "right"), and for any other value it is NaN.
    """
    to_fingers = unit(xyz[:, MIDDLE_KNUCKLE] - xyz[:, WRIST])
    across = xyz[:, INDEX_KNUCKLE] - xyz[:, LITTLE_KNUCKLE]
    to_thumb = unit(across - dot(across, to_fingers)[:, None] * to_fingers)
    handed = {"right": 1.0, "left": -1.0}.get(side, np.nan)
    return to_fingers, to_thumb, handed * np.cross(to_thumb, to_fingers)


def palm_in_shape(xyz: np.ndarray) -> np.ndarray:
    """Whether, at each instant of ``xyz`` (T, 21, 3), the palm has its usual length for the recording (see
    PALM_LENGTH_WITHIN); False where its two ends are not known."""
    length = np.linalg.norm(xyz[:, MIDDLE_KNUCKLE] - xyz[:, WRIST], axis=1)
    if not np.isfinite(length).any():
        return np.zeros(len(xyz), bool)
    with missing_is_fine():
        return np.abs(length / np.nanmedian(length) - 1.0) < PALM_LENGTH_WITHIN


@dataclass(frozen=True)
class Joint:
    """One angle of the hand that is followed over a recording."""

    key: str
    label: str
    definition: str
    points: tuple[int, ...]  # the skeleton points the angle is worked out from
    needs_side: bool = True  # whether it needs the hand's side (left or right)
    from_forearm: bool = False  # whether it also needs the forearm's direction


def _finger_joints() -> list[Joint]:
    joints = []
    for finger, (knuckle, middle, end, tip) in FINGERS.items():
        name = f"{finger.capitalize()} finger"
        palm = (WRIST, INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE)
        joints += [
            Joint(f"mcp_{finger}", f"{name}, knuckle (MCP) flexion", (
                f"How far the {finger} finger is bent at its knuckle: the angle between the line from the wrist to the knuckle and"
                " the finger's first bone, measured about the axis that runs across the palm. 0 is the finger in line with the"
                " hand." + TOWARD_PALM + LIMITS), tuple(dict.fromkeys((*palm, knuckle, middle)))),
            Joint(f"pip_{finger}", f"{name}, middle joint (PIP) flexion", (
                f"How far the {finger} finger is bent at its middle joint: the angle between its first and second bone, measured"
                " about the axis that runs across the palm. 0 is straight." + TOWARD_PALM + LIMITS),
                  tuple(dict.fromkeys((*palm, knuckle, middle, end)))),
            Joint(f"dip_{finger}", f"{name}, end joint (DIP) flexion", (
                f"How far the {finger} finger is bent at its end joint: the angle between its second and last bone, measured about"
                " the axis that runs across the palm. 0 is straight." + TOWARD_PALM + " The last bone is the shortest of the hand,"
                " so this angle is the least exact." + LIMITS), tuple(dict.fromkeys((*palm, middle, end, tip)))),
        ]
    return joints


# Every angle that is followed, in the order the app lists them.
JOINTS: tuple[Joint, ...] = (
    Joint("wrist_flexion", "Wrist flexion / extension", (
        "How far the hand is bent at the wrist toward the palm (positive, flexion) or toward the back of the hand (negative,"
        " extension): the angle between the forearm and the line from the wrist to the middle knuckle, measured out of the plane"
        " of the palm. The forearm's direction is fitted to the surface of the arm that the depth cameras see just behind the"
        " wrist. That surface is skin or a sleeve seen from one side, and the hand's own line is not exactly the forearm's when"
        " the wrist is straight, so the angle is an estimate that can be off by ten degrees or more. Follow its changes in one"
        " patient; do not read it as a goniometer measurement."),
          (WRIST, INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE), from_forearm=True),
    Joint("wrist_deviation", "Wrist radial / ulnar deviation", (
        "How far the hand is bent at the wrist toward the thumb's side (positive, radial) or toward the little finger's side"
        " (negative, ulnar): the angle between the forearm and the line from the wrist to the middle knuckle, measured in the"
        " plane of the palm. The forearm's direction is fitted to the surface of the arm that the depth cameras see just behind"
        " the wrist, so the angle is an estimate that can be off by ten degrees or more. Follow its changes in one patient; do"
        " not read it as a goniometer measurement."),
          (WRIST, INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE), needs_side=False, from_forearm=True),
    Joint("palm_turn", "Palm turn", (
        "Which way the palm faces relative to the table: 0 is palm down, 90 is the palm upright (thumb up or thumb down), 180 is"
        " palm up. A rising value is the palm turning up, a falling value the palm turning down. It is the angle between the"
        " direction out of the palm and straight down, and it has no sign: thumb up and thumb down both read 90, and the value"
        " does not tell over which edge of the hand the palm turned. The whole arm and the trunk contribute to it, not the"
        " forearm's rotation alone." + LIMITS.replace("finger", "hand")),
          (WRIST, INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE)),
    *_finger_joints(),
    Joint("thumb_mcp", "Thumb, knuckle (MCP) angle", (
        "How far the thumb is bent at its knuckle: the angle between the thumb's first two bones. 0 is straight. The angle has"
        " no sign, so a thumb bent backward reads like one bent forward." + LIMITS.replace("finger", "thumb")),
          (THUMB_BASE, THUMB_KNUCKLE, THUMB_END), needs_side=False),
    Joint("thumb_ip", "Thumb, end joint (IP) angle", (
        "How far the thumb is bent at its end joint: the angle between the thumb's last two bones. 0 is straight. The angle has"
        " no sign, so a thumb bent backward reads like one bent forward." + LIMITS.replace("finger", "thumb")),
          (THUMB_KNUCKLE, THUMB_END, THUMB_TIP), needs_side=False),
    Joint("web_angle", "Thumb-index web angle", (
        "How far the thumb is held away from the index finger at its base: the angle between the thumb's first bone (from its"
        " joint at the wrist to its knuckle) and the line from the wrist to the index finger's knuckle."
        + LIMITS.replace("finger", "thumb")), (WRIST, THUMB_BASE, THUMB_KNUCKLE, INDEX_KNUCKLE), needs_side=False),
    Joint("finger_spread", "Finger spread angle (index to little)", (
        "How far the fingers are spread: the angle between the first bone of the index finger and the first bone of the little"
        " finger, both seen flat on the palm. It cannot be read while either finger is bent more than 60 degrees out of the plane"
        " of the palm." + LIMITS), (WRIST, INDEX_KNUCKLE, MIDDLE_KNUCKLE, LITTLE_KNUCKLE, 6, 18), needs_side=False),
)
BY_KEY = {joint.key: joint for joint in JOINTS}


def hand_angles(xyz: np.ndarray, side: str) -> dict[str, np.ndarray]:
    """Every angle of ``JOINTS`` that needs no forearm, in degrees, for a hand's joints ``xyz`` (T, 21, 3).

    NaN where a point the angle needs is missing, where a bone lies too nearly
    along the axis its angle is measured about, and, for the angles that need the
    hand's ``side``, throughout unless it is "left" or "right".
    """
    to_fingers, to_thumb, out_of_palm = palm_axes(xyz, side)
    # Fingers bend about the line across the palm. Seen along it from the thumb's
    # side, a right hand's fingers close counterclockwise and a left hand's clockwise.
    hinge = np.cross(to_fingers, out_of_palm)
    angles: dict[str, np.ndarray] = {}
    for finger, (knuckle, middle, end, tip) in FINGERS.items():
        bones = [xyz[:, knuckle] - xyz[:, WRIST], xyz[:, middle] - xyz[:, knuckle], xyz[:, end] - xyz[:, middle], xyz[:, tip] - xyz[:, end]]
        for name, first, second in zip(("mcp", "pip", "dip"), bones[:-1], bones[1:]):
            angles[f"{name}_{finger}"] = bend(first, second, hinge)
    with missing_is_fine():
        angles["palm_turn"] = np.degrees(np.arccos(np.clip(-out_of_palm[:, 2], -1.0, 1.0)))
    thumb = [xyz[:, THUMB_KNUCKLE] - xyz[:, THUMB_BASE], xyz[:, THUMB_END] - xyz[:, THUMB_KNUCKLE], xyz[:, THUMB_TIP] - xyz[:, THUMB_END]]
    angles["thumb_mcp"] = angle_between(thumb[0], thumb[1])
    angles["thumb_ip"] = angle_between(thumb[1], thumb[2])
    angles["web_angle"] = angle_between(thumb[0], xyz[:, INDEX_KNUCKLE] - xyz[:, WRIST])
    # Projected onto the plane of the palm: the components of the two bones along the
    # two directions that lie in it. That plane is the same for a left and a right hand.
    flat = []
    for knuckle, middle, _, _ in (FINGERS["index"], FINGERS["little"]):
        bone = xyz[:, middle] - xyz[:, knuckle]
        on_palm = dot(bone, to_fingers)[:, None] * to_fingers + dot(bone, to_thumb)[:, None] * to_thumb
        with missing_is_fine():
            on_palm[np.linalg.norm(on_palm, axis=1) < MIN_SHARE_IN_PLANE * np.linalg.norm(bone, axis=1)] = np.nan
        flat.append(on_palm)
    angles["finger_spread"] = angle_between(flat[0], flat[1])
    return angles


def wrist_angles(xyz: np.ndarray, side: str, forearm: np.ndarray) -> dict[str, np.ndarray]:
    """Flexion and radial deviation of the wrist in degrees, from the hand's joints ``xyz`` (T, 21, 3) and the forearm's
    direction ``forearm`` (T, 3), a unit vector from the elbow toward the wrist, NaN where it is not known.

    The forearm's direction is read in the hand's own frame. Flexion (positive;
    extension negative) is how far it points out of the plane of the palm, toward
    the back of the hand. Radial deviation (positive; ulnar negative) is how far
    its line within that plane is turned from the line of the middle metacarpal
    toward the little finger's side. In a hand that is first flexed and then
    deviated about the axis out of its palm, the two are those two angles exactly.
    """
    to_fingers, to_thumb, out_of_palm = palm_axes(xyz, side)
    with missing_is_fine():
        flexion = np.degrees(np.arcsin(np.clip(-dot(forearm, out_of_palm), -1.0, 1.0)))
        deviation = np.degrees(np.arctan2(-dot(forearm, to_thumb), dot(forearm, to_fingers)))
    return {"wrist_flexion": flexion, "wrist_deviation": deviation}


# ---------------------------------------------------------------------------
# The forearm, from depth
# ---------------------------------------------------------------------------


def arm_surface(calibration: CameraCalibration, depth_raw: np.ndarray, world_from_camera: Rigid, wrist: np.ndarray,
                to_fingers: np.ndarray, palm_m: float) -> tuple[np.ndarray, int]:
    """Points (N, 3, world frame) on the surface of the arm behind the wrist, as one depth image shows it, and how the
    search ended (FITTED when there are points to fit).

    ``wrist`` is the wrist's position in the world frame, ``to_fingers`` the unit
    direction from it toward the middle knuckle and ``palm_m`` the length of the
    palm. The arm is the surface that continues from the wrist away from the
    fingers: of the depth pixels above the table and within FAR_PALMS of the wrist,
    those joined to the pixels at the wrist without a step in depth, and of these
    the ones behind the wrist, from NEAR_PALMS on. Where that surface runs off the
    edge of the picture, only the part nearer the wrist than the point where it
    leaves is used: beyond that, the picture shows only part of the arm's width.
    """
    depth = calibration.depth
    wrist_seen = calibration.color_from_depth.inverse().apply(world_from_camera.inverse().apply(wrist))
    center = depth.project(wrist_seen)
    if not (np.isfinite(center).all() and depth.contains(center)):
        return np.empty((0, 3)), OUT_OF_VIEW
    half = int(np.ceil(FAR_PALMS * palm_m * max(depth.fx, depth.fy) / wrist_seen[2]))
    thin = max(1, round(2 * half / WINDOW_PIXELS))
    u0, v0 = (int(round(c)) - half for c in center)
    columns = np.arange(max(u0, 0), min(u0 + 2 * half + 1, depth.width), thin)
    rows = np.arange(max(v0, 0), min(v0 + 2 * half + 1, depth.height), thin)
    z = depth_raw[np.ix_(rows, columns)] * calibration.depth_scale_m
    pixels = np.stack(np.meshgrid(columns, rows), axis=-1)
    points = world_from_camera.apply(calibration.color_from_depth.apply(depth.deproject(pixels, z)))
    offset = points - wrist
    distance = np.linalg.norm(offset, axis=-1)
    limb = (z > 0) & (points[..., 2] > TABLE_CLEARANCE_M) & (distance < FAR_PALMS * palm_m)
    if not limb.any():
        return np.empty((0, 3)), NO_DEPTH if not (z > 0).any() else TOO_LITTLE
    # A pixel next to a step in depth is the edge of a surface. Removing the edges
    # leaves each surface as a separate island.
    step = DEPTH_STEP_M * thin
    edge = np.zeros(z.shape, bool)
    across = limb[:, 1:] & limb[:, :-1] & (np.abs(z[:, 1:] - z[:, :-1]) > step)
    down = limb[1:] & limb[:-1] & (np.abs(z[1:] - z[:-1]) > step)
    edge[:, 1:] |= across
    edge[:, :-1] |= across
    edge[1:] |= down
    edge[:-1] |= down
    islands, _ = ndimage.label(limb & ~edge)
    at_wrist = islands[(distance < SEED_PALMS * palm_m) & (islands > 0)]
    if len(at_wrist) == 0:
        return np.empty((0, 3)), TOO_LITTLE
    arm = islands == np.bincount(at_wrist).argmax()
    behind = arm & (dot(offset, to_fingers) < 0.0) & (distance > NEAR_PALMS * palm_m)
    on_border = arm & ((pixels[..., 0] < thin) | (pixels[..., 0] >= depth.width - thin) | (pixels[..., 1] < thin) | (pixels[..., 1] >= depth.height - thin))
    if (on_border & behind).any():
        behind &= distance < distance[on_border & behind].min()
    return points[behind], FITTED if behind.any() else TOO_LITTLE


def fit_limb(points: np.ndarray, wrist: np.ndarray, palm_m: float) -> tuple[np.ndarray | None, int]:
    """The direction of a straight limb whose surface ``points`` (N, 3) lie on, as a unit vector toward ``wrist``, and how
    the fit ended; None for the direction unless that is FITTED.

    The points are cut into slices across the limb and a line is fitted to the
    slices' centers. Each center is the mean of the surface the camera sees of that
    slice, to one side of the limb's own axis by about the same amount in every
    slice, so the line is parallel to the axis whichever side the camera looks
    from; a forearm that is thicker toward the elbow tilts it by a few degrees.

    The line is found in steps, starting from the wrist: first through the points
    nearest the wrist, then, four times, through the centers of the slices of all
    points within TUBE_PALMS of the line found before. This follows the limb that
    leads to the wrist and ignores whatever else the surface includes (the trunk a
    forearm lies against, the upper arm beyond a bent elbow). (The points' own main
    direction is not a usable starting point: the visible piece of a wide sleeve
    can be as wide as it is long.)
    """
    if len(points) < MIN_POINTS:
        return None, TOO_LITTLE
    from_wrist = np.linalg.norm(points - wrist, axis=1)
    near = from_wrist < START_PALMS * palm_m
    if near.sum() < MIN_SLICE_POINTS:
        return None, TOO_LITTLE
    start = points[near].mean(axis=0)
    line = unit(wrist - start)
    for _ in range(4):
        aside = (points - start) - np.outer((points - start) @ line, line)
        inside = np.linalg.norm(aside, axis=1) < TUBE_PALMS * palm_m
        # A refitted line can swing away from the surface altogether.
        if inside.sum() < MIN_SLICE_POINTS:
            return None, TOO_LITTLE
        along = (points[inside] - wrist) @ line
        slice_of = np.floor((along - along.min()) / (SLICE_PALMS * palm_m)).astype(int)
        filled = np.nonzero(np.bincount(slice_of) >= MIN_SLICE_POINTS)[0]
        if len(filled) < MIN_SLICES or (filled[-1] - filled[0] + 1) * SLICE_PALMS < MIN_LENGTH_PALMS:
            return None, TOO_LITTLE
        centers = np.array([points[inside][slice_of == k].mean(axis=0) for k in filled])
        start = centers.mean(axis=0)
        fitted = np.linalg.svd(centers - start)[2][0]
        line = fitted if fitted @ line > 0 else -fitted
    off_line = (centers - start) - np.outer((centers - start) @ line, line)
    if np.sqrt((off_line**2).sum(axis=1).mean()) > STRAIGHT_PALMS * palm_m:
        return None, NOT_STRAIGHT
    to_wrist = wrist - start
    if np.linalg.norm(to_wrist - (to_wrist @ line) * line) > OFF_WRIST_PALMS * palm_m:
        return None, OFF_WRIST
    return line, FITTED


def forearm_axis(calibration: CameraCalibration, depth_raw: np.ndarray, world_from_camera: Rigid, wrist: np.ndarray,
                 to_fingers: np.ndarray, palm_m: float) -> tuple[np.ndarray | None, int]:
    """The forearm's direction (unit vector, world frame, from the elbow toward the wrist) as one depth image shows it,
    and how the fit ended; None for the direction unless that is FITTED."""
    points, outcome = arm_surface(calibration, depth_raw, world_from_camera, wrist, to_fingers, palm_m)
    return fit_limb(points, wrist, palm_m) if outcome == FITTED else (None, outcome)


def agreed(fits: list[tuple[np.ndarray | None, int]]) -> tuple[np.ndarray | None, int, int]:
    """One direction from the cameras' fits, the outcome, and how many cameras it rests on.

    The direction is that of the only camera that found the forearm, or the mean of
    two that agree within CAMERAS_AGREE_DEG. If no camera found it, the outcome is
    the highest-numbered of the cameras' outcomes, which is about the one whose fit
    got furthest (the outcomes are numbered roughly in the order a fit goes through
    them). If two found it and disagree, the outcome is CAMERAS_DISAGREE.
    """
    found = [axis for axis, outcome in fits if outcome == FITTED]
    if not found:
        return None, max((outcome for _, outcome in fits), default=NO_DEPTH), 0
    if len(found) > 1 and angle_between(found[0], found[1]) > CAMERAS_AGREE_DEG:
        return None, CAMERAS_DISAGREE, 0
    return unit(np.sum(found, axis=0)), FITTED, len(found)


def palm_length(xyz: np.ndarray) -> float:
    """Length of the palm in meters, wrist to middle knuckle: the median over the instants of ``xyz`` (T, 21, 3) at
    which both are known; NaN if there is none."""
    with missing_is_fine():
        return float(np.nanmedian(np.linalg.norm(xyz[:, MIDDLE_KNUCKLE] - xyz[:, WRIST], axis=1)))


@dataclass
class Forearm:
    """The forearm of one hand at chosen instants of a recording."""

    time: np.ndarray  # (K,) seconds on the recording's timeline
    axis: np.ndarray  # (K, 3) unit vector from the elbow toward the wrist, world frame; NaN where not found
    outcome: np.ndarray  # (K,) how the fit ended: FITTED or the reason it gave nothing
    cameras: np.ndarray  # (K,) how many cameras the direction rests on

    def save(self, path: Path, **tags) -> None:
        """Write to ``path``; ``tags`` say what it was worked out from, for ``load`` to check."""
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, time=self.time, axis=self.axis.astype(np.float32), outcome=self.outcome, cameras=self.cameras,
                            tags=np.array(repr(sorted(tags.items()))))
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path, **tags) -> "Forearm | None":
        """What ``save`` wrote, or None when there is no such file or it was written with other ``tags``."""
        try:
            with np.load(path) as stored:
                if str(stored["tags"]) != repr(sorted(tags.items())):
                    return None
                return cls(stored["time"], stored["axis"].astype(float), stored["outcome"], stored["cameras"])
        except (OSError, ValueError, KeyError):
            return None


def follow_forearm(cameras: dict[str, Camera], rig: RigCalibration, time: np.ndarray, xyz: np.ndarray, instants: np.ndarray,
                   progress=None) -> Forearm:
    """Fit the forearm of a hand at the given ``instants`` (indices into ``time``) from every camera's depth image.

    ``xyz`` (T, 21, 3) are the hand's joints on the skeleton's timeline ``time``.
    Only the cameras the calibration placed in the world frame are used. A depth
    image that cannot be read is an instant at which that camera measured nothing.
    ``progress`` is called periodically with the share done.
    """
    serials = [serial for serial in rig.linked if serial in cameras] or [serial for serial in (rig.reference,) if serial in cameras]
    palm_m = palm_length(xyz)
    to_fingers = unit(xyz[:, MIDDLE_KNUCKLE] - xyz[:, WRIST])
    known = np.isfinite(to_fingers).all(axis=1) & np.isfinite(xyz[:, WRIST]).all(axis=1)

    def at(k: int) -> tuple[np.ndarray | None, int, int]:
        if not known[k]:
            return None, HAND_UNKNOWN, 0
        fits = []
        for serial in serials:
            camera = cameras[serial]
            j, gap = camera.depth_index_at(time[k] - rig.time_offset_s.get(serial, 0.0))
            if abs(gap) > DEPTH_AT_S:
                fits.append((None, NO_DEPTH))
                continue
            try:
                depth_raw = camera.read_depth(j)
            except RecordingError:
                fits.append((None, NO_DEPTH))
                continue
            fits.append(forearm_axis(camera.calibration, depth_raw, rig.world_from_camera[serial], xyz[k, WRIST], to_fingers[k], palm_m))
        return agreed(fits)

    axis = np.full((len(instants), 3), np.nan)
    outcome = np.full(len(instants), HAND_UNKNOWN, dtype=np.uint8)
    count = np.zeros(len(instants), dtype=np.uint8)
    # Reading and decoding a depth image takes most of the time, and neither holds
    # the interpreter, so a few threads share the work.
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n, (found, how, seen_by) in enumerate(pool.map(at, instants)):
            outcome[n], count[n] = how, seen_by
            if found is not None:
                axis[n] = found
            if progress and n % 50 == 0:
                progress(n / max(1, len(instants)))
    return Forearm(time[instants], axis, outcome, count)
