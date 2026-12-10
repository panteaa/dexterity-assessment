"""Joint angles of hands built at known angles, the forearm fitted to rendered depth images, and how both are reported."""

from types import SimpleNamespace

import numpy as np
import pytest

from test_measures import a_test, shuttle
from ue_assess import curves, measures, rom
from ue_assess.geometry.camera import CameraCalibration, Intrinsics, Rigid
from ue_assess.io.recording import RecordingError
from ue_assess.model import ESTIMATED, MEASURED, UNAVAILABLE, UNRELIABLE
from ue_assess.pose.fuse import MISSING, ONE_VIEW, TWO_VIEWS, Hand3D, Skeleton3D

FINGER_NAMES = ("index", "middle", "ring", "little")
# Where each finger's knuckle lies in a flat right hand that points along x with its palm down (thumb toward +y), in
# meters from the wrist, and the lengths of a finger's three bones.
KNUCKLES = {"index": (0.080, 0.025), "middle": (0.080, 0.0), "ring": (0.075, -0.020), "little": (0.065, -0.040)}
BONES_M = (0.040, 0.025, 0.020)
THUMB_BASE = (0.025, 0.030)
THUMB_BONES_M = (0.035, 0.030, 0.025)
PALM_M = 0.080


def about_z(vectors: np.ndarray, degrees) -> np.ndarray:
    """Vectors (T, 3) turned about z, counterclockwise seen from above."""
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.stack([c * vectors[:, 0] - s * vectors[:, 1], s * vectors[:, 0] + c * vectors[:, 1], vectors[:, 2]], axis=1)


def a_pose(seed: int) -> np.ndarray:
    """A rotation that leaves nothing of the hand lined up with the world's axes."""
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def built_hand(side: str = "right", *, samples: int = 1, mcp=0.0, pip=0.0, dip=0.0, thumb_mcp=0.0, thumb_ip=0.0, web=40.0,
               index_out=0.0, little_out=0.0, pose: np.ndarray | None = None, at=(0.0, 0.0, 0.0)) -> np.ndarray:
    """Joints (samples, 21, 3) of a hand whose joints are bent by the given angles in degrees.

    Each angle is one number or one per sample; ``mcp``, ``pip`` and ``dip`` may also be a dict by finger. Before
    ``pose`` (a rotation) and ``at`` (where the wrist goes) are applied, the palm lies flat in the xy plane, palm
    down, fingers along x. ``index_out`` and ``little_out`` turn the first bone of those fingers away from the middle
    finger, within the palm's plane. A left hand is the mirror image of the right.
    """
    mirror = 1.0 if side == "right" else -1.0
    ones = np.ones(samples)
    xyz = np.zeros((samples, 21, 3))

    def of(angle, finger):
        return (angle.get(finger, 0.0) if isinstance(angle, dict) else angle) * ones

    for finger, (knuckle, middle, end, tip) in rom.FINGERS.items():
        xyz[:, knuckle, :2] = KNUCKLES[finger]
        folded = np.cumsum([of(mcp, finger), of(pip, finger), of(dip, finger)], axis=0)
        out = {"index": index_out, "little": -np.asarray(little_out)}.get(finger, 0.0) * ones
        for bone, (start, stop) in enumerate(((knuckle, middle), (middle, end), (end, tip))):
            # Bending toward the palm takes a finger that points along x down toward -z.
            direction = np.stack([np.cos(np.radians(folded[bone])), 0.0 * ones, -np.sin(np.radians(folded[bone]))], axis=1)
            if bone == 0:
                direction = about_z(direction, out)
            xyz[:, stop] = xyz[:, start] + BONES_M[bone] * direction
    xyz[:, 1, :2] = THUMB_BASE
    toward_index = np.tile(np.array([*KNUCKLES["index"], 0.0]) / np.linalg.norm(KNUCKLES["index"]), (samples, 1))
    turned = np.cumsum([web * ones, thumb_mcp * ones, thumb_ip * ones], axis=0)
    for bone in range(3):
        xyz[:, 2 + bone] = xyz[:, 1 + bone] + THUMB_BONES_M[bone] * about_z(toward_index, turned[bone])
    xyz[..., 1] *= mirror
    if pose is not None:
        xyz = xyz @ pose.T
    return xyz + np.asarray(at)


def forearm_for(side: str, flexion: float, deviation: float, pose: np.ndarray | None = None) -> np.ndarray:
    """The direction of the forearm, elbow to wrist, of a ``built_hand`` whose wrist is flexed and deviated by the
    given angles."""
    mirror = 1.0 if side == "right" else -1.0
    f, d = np.radians(flexion), np.radians(deviation)
    # In the unposed hand the fingers point along x, the thumb's side is +y (right hand) and the palm faces -z.
    axis = np.cos(f) * np.array([np.cos(d), -mirror * np.sin(d), 0.0]) - np.sin(f) * np.array([0.0, 0.0, -1.0])
    return axis if pose is None else pose @ axis


# ---------------------------------------------------------------------------
# Angles from the skeleton
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("seed", [None, 1, 2])
def test_finger_angles_of_a_hand_built_at_known_angles_are_recovered(side, seed):
    mcp = {"index": 35.0, "middle": 50.0, "ring": 62.0, "little": 10.0}
    pip = {"index": 20.0, "middle": 75.0, "ring": 5.0, "little": 90.0}
    dip = {"index": 10.0, "middle": 30.0, "ring": 0.0, "little": 45.0}
    pose = None if seed is None else a_pose(seed)
    angles = rom.hand_angles(built_hand(side, mcp=mcp, pip=pip, dip=dip, thumb_mcp=25.0, thumb_ip=40.0, web=55.0, pose=pose,
                                        at=(0.4, 0.1, 0.2)), side)
    for finger in FINGER_NAMES:
        assert angles[f"mcp_{finger}"][0] == pytest.approx(mcp[finger], abs=1e-9)
        assert angles[f"pip_{finger}"][0] == pytest.approx(pip[finger], abs=1e-9)
        assert angles[f"dip_{finger}"][0] == pytest.approx(dip[finger], abs=1e-9)
    assert angles["thumb_mcp"][0] == pytest.approx(25.0, abs=1e-9)
    assert angles["thumb_ip"][0] == pytest.approx(40.0, abs=1e-9)
    assert angles["web_angle"][0] == pytest.approx(55.0, abs=1e-9)


@pytest.mark.parametrize("side", ["right", "left"])
def test_a_finger_bent_backward_reads_negative(side):
    angles = rom.hand_angles(built_hand(side, mcp=-20.0, pip=-10.0, dip=-5.0, pose=a_pose(3)), side)
    assert angles["mcp_index"][0] == pytest.approx(-20.0) and angles["pip_ring"][0] == pytest.approx(-10.0)
    assert angles["dip_little"][0] == pytest.approx(-5.0)


def test_the_same_points_read_as_the_other_hand_bend_the_other_way():
    # Which face is the palm follows from the side alone, which is why an unknown side has no signed angle.
    angles = rom.hand_angles(built_hand("right", mcp=30.0, pip=40.0), "left")
    assert angles["mcp_middle"][0] == pytest.approx(-30.0) and angles["pip_middle"][0] == pytest.approx(-40.0)


def test_without_the_side_only_the_angles_that_have_no_sign_are_given():
    angles = rom.hand_angles(built_hand("right", mcp=30.0, thumb_mcp=20.0, index_out=10.0, little_out=15.0), "unknown")
    assert all(np.isnan(angles[joint.key][0]) for joint in rom.JOINTS if joint.needs_side and not joint.from_forearm)
    assert angles["thumb_mcp"][0] == pytest.approx(20.0) and angles["web_angle"][0] == pytest.approx(40.0)
    assert {joint.key for joint in rom.JOINTS if not joint.needs_side} == {"wrist_deviation", "thumb_mcp", "thumb_ip", "web_angle",
                                                                             "finger_spread"}


@pytest.mark.parametrize("side", ["right", "left"])
def test_finger_spread_is_the_angle_between_index_and_little_finger_seen_flat_on_the_palm(side):
    angles = rom.hand_angles(built_hand(side, index_out=12.0, little_out=20.0, pose=a_pose(4)), side)
    assert angles["finger_spread"][0] == pytest.approx(32.0, abs=1e-9)
    # Bending both fingers at the knuckle shortens what is seen of them on the palm, not the angle between them there...
    bent = rom.hand_angles(built_hand(side, mcp=40.0, index_out=0.0, little_out=0.0), side)
    assert bent["finger_spread"][0] == pytest.approx(0.0, abs=1e-6)
    # ... and beyond 60 degrees too little of them is visible to decide.
    assert np.isnan(rom.hand_angles(built_hand(side, mcp=70.0), side)["finger_spread"][0])


@pytest.mark.parametrize("side", ["right", "left"])
def test_palm_turn_is_0_palm_down_90_upright_and_180_palm_up(side):
    for roll, turn in ((0.0, 0.0), (35.0, 35.0), (90.0, 90.0), (-90.0, 90.0), (180.0, 180.0)):
        c, s = np.cos(np.radians(roll)), np.sin(np.radians(roll))
        about_fingers = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        heading = about_z(np.eye(3), 50.0).T
        angles = rom.hand_angles(built_hand(side, mcp=20.0, pose=heading @ about_fingers), side)
        assert angles["palm_turn"][0] == pytest.approx(turn, abs=1e-6)


def test_an_angle_is_missing_exactly_where_a_point_it_needs_is():
    xyz = built_hand("right", samples=4, mcp=30.0, pip=20.0, dip=10.0)
    xyz[1, 7] = np.nan  # the index finger's end joint
    xyz[2, 3] = np.nan  # the thumb's end joint
    xyz[3, 0] = np.nan  # the wrist
    angles = rom.hand_angles(xyz, "right")
    missing = {key: np.isnan(values).tolist() for key, values in angles.items()}
    assert missing["pip_index"] == [False, True, False, True] and missing["dip_index"] == [False, True, False, True]
    assert missing["mcp_index"] == [False, False, False, True] and missing["pip_middle"] == [False, False, False, True]
    assert missing["thumb_mcp"] == [False, False, True, False] and missing["thumb_ip"] == [False, False, True, False]
    assert missing["web_angle"] == [False, False, False, True] and missing["palm_turn"] == [False, False, False, True]


def test_a_bone_that_lies_along_the_axis_it_would_turn_about_gives_no_angle():
    hinge = np.array([[0.0, 1.0, 0.0]])
    along_x = np.array([[1.0, 0.0, 0.0]])
    assert rom.bend(along_x, np.array([[0.0, 0.0, -1.0]]), hinge)[0] == pytest.approx(90.0)
    # 70 degrees out of the plane the angle is measured in: a third of the bone is left in it.
    steep = np.array([[np.cos(np.radians(70.0)), np.sin(np.radians(70.0)), 0.0]])
    assert np.isnan(rom.bend(along_x, steep, hinge)[0]) and np.isnan(rom.bend(steep, along_x, hinge)[0])
    assert rom.bend(along_x, about_z(along_x, 50.0), hinge)[0] == pytest.approx(0.0)


@pytest.mark.parametrize("side", ["right", "left"])
@pytest.mark.parametrize("flexion, deviation", [(0.0, 0.0), (35.0, 0.0), (-50.0, 0.0), (0.0, 20.0), (0.0, -30.0), (25.0, -15.0), (-40.0, 10.0)])
def test_wrist_angles_of_a_hand_set_at_known_angles_to_the_forearm_are_recovered(side, flexion, deviation):
    pose = a_pose(7)
    angles = rom.wrist_angles(built_hand(side, mcp=30.0, pose=pose), side, forearm_for(side, flexion, deviation, pose)[None])
    assert angles["wrist_flexion"][0] == pytest.approx(flexion, abs=1e-9)
    assert angles["wrist_deviation"][0] == pytest.approx(deviation, abs=1e-9)


@pytest.mark.parametrize("side", ["right", "left"])
def test_wrist_flexion_is_toward_the_palm_and_radial_deviation_toward_the_thumb(side):
    forearm = np.array([[1.0, 0.0, 0.0]])  # level, pointing away from the elbow along x
    mirror = 1.0 if side == "right" else -1.0
    # Palm down, the hand dropped by 30 degrees at the wrist: its fingers point downward, toward its palm.
    c, s = np.cos(np.radians(30.0)), np.sin(np.radians(30.0))
    dropped = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    xyz = built_hand(side, pose=dropped)
    assert xyz[0, 9, 2] < xyz[0, 0, 2]
    assert rom.wrist_angles(xyz, side, forearm)["wrist_flexion"][0] == pytest.approx(30.0)
    assert rom.wrist_angles(built_hand(side, pose=dropped.T), side, forearm)["wrist_flexion"][0] == pytest.approx(-30.0)
    # Palm down, the hand swung 20 degrees toward its thumb's side.
    xyz = built_hand(side, pose=about_z(np.eye(3), mirror * 20.0).T)
    assert mirror * xyz[0, 9, 1] > 0
    assert rom.wrist_angles(xyz, side, forearm)["wrist_deviation"][0] == pytest.approx(20.0)
    assert rom.wrist_angles(xyz, side, forearm)["wrist_flexion"][0] == pytest.approx(0.0, abs=1e-9)


def test_wrist_angles_are_missing_without_the_forearm_and_flexion_without_the_side():
    xyz = built_hand("right", samples=2)
    forearm = np.array([[1.0, 0.0, 0.0], [np.nan, np.nan, np.nan]])
    angles = rom.wrist_angles(xyz, "right", forearm)
    assert np.isnan(angles["wrist_flexion"]).tolist() == [False, True] and np.isnan(angles["wrist_deviation"]).tolist() == [False, True]
    unsided = rom.wrist_angles(xyz, "unknown", forearm)
    assert np.isnan(unsided["wrist_flexion"][0]) and unsided["wrist_deviation"][0] == pytest.approx(0.0)


def test_a_hand_put_together_at_the_wrong_size_is_told_by_the_length_of_its_palm():
    xyz = built_hand("right", samples=50)
    xyz[10, 9, 0] *= 1.3
    xyz[11, 9, 0] *= 0.7
    xyz[12, 9, 0] *= 1.1
    xyz[13, 0] = np.nan
    in_shape = rom.palm_in_shape(xyz)
    assert in_shape[[10, 11, 13]].tolist() == [False, False, False] and in_shape[12] and in_shape.sum() == 47
    assert not rom.palm_in_shape(np.full((5, 21, 3), np.nan)).any()


def test_every_joint_is_listed_once_with_a_definition_that_states_its_limits():
    keys = [joint.key for joint in rom.JOINTS]
    assert len(set(keys)) == len(keys) == 19 and keys[:3] == ["wrist_flexion", "wrist_deviation", "palm_turn"]
    for joint in rom.JOINTS:
        assert joint.label and joint.definition.endswith(".")
        assert "goniometer" in joint.definition
    assert set(rom.hand_angles(built_hand(), "right")) | {"wrist_flexion", "wrist_deviation"} == set(keys)


# ---------------------------------------------------------------------------
# The forearm in a depth image
# ---------------------------------------------------------------------------

DEPTH = Intrinsics(width=320, height=240, fx=300.0, fy=300.0, cx=159.5, cy=119.5)
CALIBRATION = CameraCalibration("above", DEPTH, DEPTH, Rigid(), 0.001)
WRIST = np.array([0.5, 0.0, 0.12])
FOREARM_RADIUS_M, HAND_RADIUS_M = 0.025, 0.02


def looking_at(target: np.ndarray, from_where) -> Rigid:
    """Where a camera at ``from_where`` that looks at ``target`` is in the world: world_from_camera."""
    forward = rom.unit(np.asarray(target) - np.asarray(from_where))
    right = rom.unit(np.cross(forward, [0.0, 0.0, 1.0]))
    return Rigid(np.column_stack([right, np.cross(forward, right), forward]), np.asarray(from_where, dtype=float))


ABOVE = looking_at(WRIST, (0.5, -0.25, 0.75))
FROM_THE_SIDE = looking_at(WRIST, (0.9, -0.45, 0.55))


def rod(start: np.ndarray, end: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, float]:
    return np.asarray(start, dtype=float), np.asarray(end, dtype=float), radius


def depth_image(world_from_camera: Rigid, rods: list[tuple[np.ndarray, np.ndarray, float]], noise_m: float = 0.0, seed: int = 0) -> np.ndarray:
    """What a depth camera sees of round rods with rounded ends over a table at z = 0, as a raw image in millimeters."""
    u, v = np.meshgrid(np.arange(DEPTH.width), np.arange(DEPTH.height))
    rays = world_from_camera.rotate(DEPTH.rays(np.stack([u, v], axis=-1)))  # each reaches depth z at z times itself
    eye = world_from_camera.t
    with np.errstate(divide="ignore", invalid="ignore"):
        depth = np.where(rays[..., 2] < 0, -eye[2] / rays[..., 2], np.inf)
        for start, end, radius in rods:
            axis = rom.unit(end - start)
            across = rays - (rays @ axis)[..., None] * axis
            offset = (eye - start) - ((eye - start) @ axis) * axis
            a, b, c = (across**2).sum(axis=-1), 2.0 * across @ offset, offset @ offset - radius**2
            reach = (-b - np.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)
            along = (eye - start + reach[..., None] * rays) @ axis
            hit = np.isfinite(reach) & (reach > 0) & (along >= 0.0) & (along <= np.linalg.norm(end - start))
            depth = np.where(hit & (reach < depth), reach, depth)
            for center in (start, end):
                a, b, c = (rays**2).sum(axis=-1), 2.0 * rays @ (eye - center), (eye - center) @ (eye - center) - radius**2
                reach = (-b - np.sqrt(b**2 - 4.0 * a * c)) / (2.0 * a)
                depth = np.where(np.isfinite(reach) & (reach > 0) & (reach < depth), reach, depth)
    if noise_m:
        depth = depth + np.random.default_rng(seed).normal(0.0, noise_m, depth.shape)
    return np.where(np.isfinite(depth), np.round(depth / CALIBRATION.depth_scale_m), 0).astype(np.uint16)


def an_arm(heading_deg: float = 180.0, rise_deg: float = 0.0, length_m: float = 0.26, hand_heading_deg: float | None = None,
           wrist=WRIST) -> tuple[list, np.ndarray, np.ndarray]:
    """A forearm that reaches the wrist from the direction ``heading_deg`` (180: from -x), rising toward the elbow by
    ``rise_deg``, and a hand going on from the wrist. Returns the rods, the forearm's true direction (elbow to wrist)
    and the hand's direction."""
    heading, rise = np.radians(heading_deg), np.radians(rise_deg)
    to_elbow = np.array([np.cos(heading) * np.cos(rise), np.sin(heading) * np.cos(rise), np.sin(rise)])
    hand_heading = np.radians(heading_deg + 180.0 if hand_heading_deg is None else hand_heading_deg)
    to_fingers = np.array([np.cos(hand_heading), np.sin(hand_heading), 0.0])
    rods = [rod(wrist + length_m * to_elbow, wrist, FOREARM_RADIUS_M), rod(wrist, wrist + 0.16 * to_fingers, HAND_RADIUS_M)]
    return rods, -to_elbow, to_fingers


def fitted(view: Rigid, rods: list, to_fingers: np.ndarray, wrist=WRIST, **how) -> tuple[np.ndarray | None, int]:
    return rom.forearm_axis(CALIBRATION, depth_image(view, rods, **how), view, np.asarray(wrist), to_fingers, PALM_M)


@pytest.mark.parametrize("view", [ABOVE, FROM_THE_SIDE])
@pytest.mark.parametrize("heading_deg, rise_deg", [(180.0, 0.0), (150.0, 0.0), (215.0, 0.0), (180.0, 20.0), (160.0, -12.0), (200.0, 35.0)])
def test_the_direction_of_a_straight_forearm_is_found_to_within_a_few_degrees(view, heading_deg, rise_deg):
    rods, truth, to_fingers = an_arm(heading_deg, rise_deg)
    axis, outcome = fitted(view, rods, to_fingers, noise_m=0.002)
    assert outcome == rom.FITTED
    assert np.linalg.norm(axis) == pytest.approx(1.0)
    assert rom.angle_between(axis, truth) < 2.0


def test_the_forearm_is_found_whichever_way_the_hand_is_bent_at_the_wrist():
    for hand_heading in (0.0, 40.0, -50.0):
        rods, truth, to_fingers = an_arm(180.0, 10.0, hand_heading_deg=hand_heading)
        axis, outcome = fitted(ABOVE, rods, to_fingers, noise_m=0.002)
        assert outcome == rom.FITTED and rom.angle_between(axis, truth) < 4.0


def test_a_forearm_lying_on_the_table_is_found():
    wrist = np.array([0.5, 0.0, FOREARM_RADIUS_M])
    rods, truth, to_fingers = an_arm(170.0, 0.0, wrist=wrist)
    axis, outcome = fitted(ABOVE, rods, to_fingers, wrist=wrist, noise_m=0.002)
    assert outcome == rom.FITTED and rom.angle_between(axis, truth) < 5.0


def test_the_upper_arm_beyond_a_bent_elbow_does_not_turn_the_forearm():
    rods, truth, to_fingers = an_arm(180.0, 0.0, length_m=0.24)
    elbow = rods[0][0]
    rods.append(rod(elbow, elbow + np.array([0.0, 0.25, 0.10]), 0.04))
    axis, outcome = fitted(ABOVE, rods, to_fingers, noise_m=0.002)
    # Either the forearm is followed and the upper arm left aside, or the fit declines; it never returns a mix of the two.
    assert outcome in (rom.FITTED, rom.NOT_STRAIGHT)
    if outcome == rom.FITTED:
        assert rom.angle_between(axis, truth) < 8.0


def test_too_short_a_piece_of_forearm_gives_no_direction():
    rods, _, to_fingers = an_arm(180.0, 0.0, length_m=0.07)
    assert fitted(ABOVE, rods, to_fingers) == (None, rom.TOO_LITTLE)


def test_a_hand_with_no_arm_behind_it_gives_no_direction():
    rods, _, to_fingers = an_arm()
    assert fitted(ABOVE, rods[1:], to_fingers) == (None, rom.TOO_LITTLE)


def test_a_forearm_that_leaves_the_picture_is_used_only_as_far_as_it_is_whole():
    # The wrist is near the picture's edge, and the forearm runs out of it after about one palm length.
    view = looking_at(WRIST + [0.31, 0.0, 0.0], (0.81, -0.25, 0.75))
    rods, truth, to_fingers = an_arm(180.0, 0.0)
    pixel = DEPTH.project(view.inverse().apply(WRIST))
    assert DEPTH.contains(pixel) and pixel[0] < 60
    axis, outcome = fitted(view, rods, to_fingers)
    assert outcome in (rom.TOO_LITTLE, rom.FITTED)
    if outcome == rom.FITTED:
        assert rom.angle_between(axis, truth) < 8.0
    # Seen whole, the same arm is fitted.
    assert fitted(ABOVE, rods, to_fingers)[1] == rom.FITTED


def test_a_wrist_outside_the_picture_and_an_image_without_depth_are_told_apart():
    rods, _, to_fingers = an_arm()
    away = looking_at(WRIST + [0.6, 0.0, 0.0], (1.1, -0.25, 0.75))
    assert fitted(away, rods, to_fingers) == (None, rom.OUT_OF_VIEW)
    nothing = np.zeros((DEPTH.height, DEPTH.width), np.uint16)
    assert rom.forearm_axis(CALIBRATION, nothing, ABOVE, WRIST, to_fingers, PALM_M) == (None, rom.NO_DEPTH)


def test_a_surface_that_bends_is_not_taken_for_a_forearm():
    # Slices' centers on an arc that bows by a quarter of a palm over two palm lengths.
    along = np.repeat(np.linspace(0.04, 0.20, 9), 40)
    bow = 0.06 * np.sin(np.pi * (along - 0.04) / 0.16)
    rng = np.random.default_rng(0)
    points = WRIST + np.column_stack([-along, bow + rng.normal(0, 0.004, len(along)), rng.normal(0, 0.004, len(along))])
    assert rom.fit_limb(points, WRIST, PALM_M) == (None, rom.NOT_STRAIGHT)
    straight = WRIST + np.column_stack([-along, rng.normal(0, 0.004, len(along)), rng.normal(0, 0.004, len(along))])
    axis, outcome = rom.fit_limb(straight, WRIST, PALM_M)
    assert outcome == rom.FITTED and rom.angle_between(axis, [1.0, 0.0, 0.0]) < 2.0


def test_a_limb_that_does_not_lead_to_the_wrist_is_not_the_forearm():
    along = np.repeat(np.linspace(0.04, 0.20, 9), 40)
    rng = np.random.default_rng(0)
    passing_by = WRIST + np.column_stack([-0.06 + 0.0 * along + rng.normal(0, 0.004, len(along)), along - 0.12, rng.normal(0, 0.004, len(along))])
    assert rom.fit_limb(passing_by, WRIST, PALM_M)[1] in (rom.OFF_WRIST, rom.TOO_LITTLE)
    assert rom.fit_limb(passing_by[:30], WRIST, PALM_M) == (None, rom.TOO_LITTLE)


def test_two_cameras_that_agree_are_averaged_and_two_that_do_not_give_nothing():
    one, other = rom.unit(np.array([1.0, 0.0, 0.0])), rom.unit(np.array([np.cos(np.radians(12.0)), np.sin(np.radians(12.0)), 0.0]))
    axis, outcome, cameras = rom.agreed([(one, rom.FITTED), (other, rom.FITTED)])
    assert outcome == rom.FITTED and cameras == 2 and rom.angle_between(axis, one) == pytest.approx(6.0)
    far = np.array([np.cos(np.radians(30.0)), np.sin(np.radians(30.0)), 0.0])
    assert rom.agreed([(one, rom.FITTED), (far, rom.FITTED)]) == (None, rom.CAMERAS_DISAGREE, 0)
    axis, outcome, cameras = rom.agreed([(None, rom.TOO_LITTLE), (other, rom.FITTED)])
    assert outcome == rom.FITTED and cameras == 1 and rom.angle_between(axis, other) == pytest.approx(0.0, abs=1e-6)
    assert rom.agreed([(None, rom.OUT_OF_VIEW), (None, rom.NOT_STRAIGHT)]) == (None, rom.NOT_STRAIGHT, 0)
    assert rom.agreed([]) == (None, rom.NO_DEPTH, 0)


def test_two_cameras_on_either_side_find_the_same_forearm():
    rods, truth, to_fingers = an_arm(170.0, 15.0)
    fits = [fitted(view, rods, to_fingers, noise_m=0.002, seed=seed) for seed, view in enumerate((ABOVE, FROM_THE_SIDE))]
    axis, outcome, cameras = rom.agreed(fits)
    assert outcome == rom.FITTED and cameras == 2 and rom.angle_between(axis, truth) < 4.0


def test_every_way_a_fit_can_end_has_its_reason_in_plain_words():
    outcomes = (rom.HAND_UNKNOWN, rom.NO_DEPTH, rom.OUT_OF_VIEW, rom.TOO_LITTLE, rom.NOT_STRAIGHT, rom.OFF_WRIST, rom.CAMERAS_DISAGREE)
    assert set(rom.WHY_NOT) == set(outcomes) and rom.FITTED not in rom.WHY_NOT
    assert sorted((rom.FITTED, *outcomes)) == list(range(8))


class DepthCamera:
    """As much of a recording's camera as following the forearm reads."""

    def __init__(self, view: Rigid, images: list[np.ndarray | None], fps: float = 30.0):
        self.calibration, self.view, self.images, self.fps = CALIBRATION, view, images, fps

    def depth_index_at(self, time: float) -> tuple[int, float]:
        index = int(np.clip(round(time * self.fps), 0, len(self.images) - 1))
        return index, index / self.fps - time

    def read_depth(self, index: int) -> np.ndarray:
        if self.images[index] is None:
            raise RecordingError("unreadable")
        return self.images[index]


def test_the_forearm_is_followed_through_a_recording_and_each_instant_says_how_it_ended(tmp_path):
    rods, truth, to_fingers = an_arm(180.0, 10.0)
    picture = {name: depth_image(view, rods) for name, view in (("above", ABOVE), ("side", FROM_THE_SIDE))}
    time = np.arange(6) / 30.0
    xyz = np.tile(built_hand("right", pose=about_z(np.eye(3), 0.0), at=WRIST), (6, 1, 1))
    assert rom.palm_length(xyz) == pytest.approx(PALM_M)
    xyz[4] = np.nan
    cameras = {"above": DepthCamera(ABOVE, [picture["above"]] * 3 + [None, picture["above"], picture["above"]]),
               "side": DepthCamera(FROM_THE_SIDE, [picture["side"], picture["side"], None, None, picture["side"], picture["side"]])}
    rig = SimpleNamespace(linked=["above", "side"], reference="above", time_offset_s={"side": 0.0},
                          world_from_camera={"above": ABOVE, "side": FROM_THE_SIDE})
    forearm = rom.follow_forearm(cameras, rig, time, xyz, np.arange(6))
    assert forearm.outcome.tolist() == [rom.FITTED, rom.FITTED, rom.FITTED, rom.NO_DEPTH, rom.HAND_UNKNOWN, rom.FITTED]
    assert forearm.cameras.tolist() == [2, 2, 1, 0, 0, 2]
    assert np.isnan(forearm.axis[3:5]).all() and (rom.angle_between(forearm.axis[[0, 1, 2, 5]], truth) < 4.0).all()
    assert forearm.time.tolist() == time.tolist()

    # A picture taken too long before or after the instant does not count as one of that instant.
    late = rom.follow_forearm({"above": DepthCamera(ABOVE, [picture["above"]], fps=30.0)}, rig, time + 1.0, xyz, np.arange(2))
    assert late.outcome.tolist() == [rom.NO_DEPTH, rom.NO_DEPTH]

    forearm.save(tmp_path / "forearm.npz", fit=1, hand=123)
    again = rom.Forearm.load(tmp_path / "forearm.npz", fit=1, hand=123)
    assert again.outcome.tolist() == forearm.outcome.tolist() and np.allclose(again.axis, forearm.axis, atol=1e-6, equal_nan=True)
    assert rom.Forearm.load(tmp_path / "forearm.npz", fit=2, hand=123) is None
    assert rom.Forearm.load(tmp_path / "forearm.npz", fit=1, hand=124) is None
    assert rom.Forearm.load(tmp_path / "missing.npz", fit=1, hand=123) is None


# ---------------------------------------------------------------------------
# The curves and the range of motion as the app gets them
# ---------------------------------------------------------------------------


# A test whose timed part is the whole recording, so that only what a test is about lowers the trust in a value.
WHOLE = a_test("BBT", [], 0.0, float(shuttle()[0][-1]))


def a_recording(side: str = "right", *, state: int = TWO_VIEWS, **angles) -> tuple[Skeleton3D, np.ndarray]:
    """A hand that goes to and fro over the table with its joints bent as ``built_hand`` takes them, one value per
    sample or one for all. Returns the skeleton and its time."""
    time, wrist = shuttle()
    xyz = built_hand(side, samples=len(time), **angles) + wrist[:, None, :]
    hand = Hand3D(side=side, side_evidence={"shape": 1.0, "detector_label": 1.0, "agree": True}, xyz=xyz, error_mm=np.full((len(time), 21), 3.0),
                  state=np.full((len(time), 21), state, dtype=np.uint8), occluded=np.zeros((len(time), 21), bool))
    return Skeleton3D(time=time, hands=[hand], cameras_used=["front", "side"] if state == TWO_VIEWS else ["front"]), time


def a_forearm(skeleton: Skeleton3D, side: str, flexion, deviation=0.0, outcome: int = rom.FITTED, cameras: int = 2) -> rom.Forearm:
    """The forearm a fit would give for a ``built_hand`` (unposed) whose wrist is flexed by ``flexion`` (one number
    or one per sample of the skeleton)."""
    instants = curves.forearm_instants(skeleton.time, skeleton.hands[0])
    flexion, deviation = (np.broadcast_to(angle, len(skeleton.time))[instants] for angle in (flexion, deviation))
    axis = np.array([forearm_for(side, f, d) for f, d in zip(flexion, deviation)])
    found = np.full(len(instants), outcome, dtype=np.uint8)
    return rom.Forearm(skeleton.time[instants], np.where((found == rom.FITTED)[:, None], axis, np.nan), found,
                       np.where(found == rom.FITTED, cameras, 0).astype(np.uint8))


def column(timeline: curves.Timeline, key: str) -> np.ndarray:
    return timeline.values[:, [entry["key"] for entry in timeline.described["series"]].index(key)]


def joint(timeline: curves.Timeline, key: str) -> dict:
    return next(entry for entry in timeline.rom["joints"] if entry["key"] == key)


def swinging(time: np.ndarray, low: float, high: float, period_s: float = 2.0) -> np.ndarray:
    return (low + high) / 2.0 + (high - low) / 2.0 * np.sin(2 * np.pi * time / period_s)


@pytest.fixture(scope="module")
def flexing() -> tuple[curves.Timeline, np.ndarray, dict]:
    """A right hand whose fingers open and close, with a wrist that flexes and extends, seen by two cameras."""
    time, _ = shuttle()
    bent = {"mcp": swinging(time, 10.0, 70.0), "pip": swinging(time, 5.0, 95.0, 3.0), "dip": swinging(time, 0.0, 40.0, 1.5),
            "thumb_mcp": swinging(time, 10.0, 30.0), "thumb_ip": 20.0, "web": swinging(time, 30.0, 60.0, 4.0)}
    skeleton, time = a_recording("right", **bent)
    forearm = a_forearm(skeleton, "right", swinging(skeleton.time, -30.0, 20.0, 2.5), -10.0)
    return curves.timeline(skeleton, WHOLE, {}, forearm), time, bent


def test_the_series_are_listed_in_order_on_one_timeline(flexing):
    timeline, time, _ = flexing
    described = timeline.described
    keys = [entry["key"] for entry in described["series"]]
    assert keys == ["wrist_speed", "tip_speed_thumb", "tip_speed_index", "tip_speed_middle", "tip_speed_ring", "tip_speed_little",
                    "acceleration", "jerk", "height", "out_of_plane", "opening", "finger_spread",
                    *(f"rom_{joint.key}" for joint in rom.JOINTS)]
    assert [entry["group"] for entry in described["series"]] == ["Speed"] * 8 + ["Path"] * 2 + ["Hand shape"] * 2 + ["Range of motion"] * 19
    assert [entry["unit"] for entry in described["series"]] == ["m/s"] * 6 + ["m/s²", "m/s³", "cm", "cm", "mm", "mm"] + ["deg"] * 19
    assert described["file"] == "curves.f32" and described["dtype"] == "float32"
    assert described["shape"] == [described["samples"], len(keys)] == list(timeline.values.shape)
    assert timeline.values.dtype == np.float32
    assert described["t0"] == 0.0 and described["dt"] == pytest.approx(1 / 30.0)
    assert described["t0"] + described["dt"] * (described["samples"] - 1) == pytest.approx(time[-1], abs=described["dt"])
    for entry in described["series"]:
        assert entry["label"] and entry["definition"].endswith(".") and entry["status"] in (MEASURED, ESTIMATED, UNRELIABLE, UNAVAILABLE)
        assert isinstance(entry["reasons"], list)


def test_the_wrist_speed_series_is_the_speed_curve_of_the_measures(flexing):
    timeline, time, bent = flexing
    skeleton, _ = a_recording("right", **bent)
    speed = measures.compute(skeleton, WHOLE, {})["curves"]["speed"]
    assert speed["t0"] == timeline.described["t0"] and speed["dt"] == timeline.described["dt"]
    assert np.allclose(column(timeline, "wrist_speed"), np.array(speed["values"], dtype=float), atol=1e-4)
    assert np.nanmax(column(timeline, "height")) == pytest.approx(10.0, abs=0.05)  # the shuttle runs 10 cm above the table
    assert np.nanmax(column(timeline, "out_of_plane")) == pytest.approx(0.0, abs=0.01)
    # At the peak of a minimum-jerk reach of 24 cm in 0.8 s the acceleration is zero and the jerk is 60 * 0.24 / 0.8**3 / 2.
    at_peak = int(np.nanargmax(column(timeline, "wrist_speed")))
    assert column(timeline, "acceleration")[at_peak] < 0.3
    assert column(timeline, "jerk")[at_peak] == pytest.approx(30 * 0.24 / 0.8**3, rel=0.15)


def test_each_joints_series_follows_the_angle_the_hand_was_built_at(flexing):
    timeline, time, bent = flexing
    grid = timeline.described["t0"] + timeline.described["dt"] * np.arange(timeline.described["samples"])
    for key, built in (("mcp_index", bent["mcp"]), ("pip_ring", bent["pip"]), ("dip_little", bent["dip"]), ("thumb_mcp", bent["thumb_mcp"]),
                       ("web_angle", bent["web"])):
        expected = np.interp(grid, time, built)
        assert np.allclose(column(timeline, f"rom_{key}"), expected, atol=0.5), key
    assert np.allclose(column(timeline, "rom_wrist_flexion"), swinging(grid, -30.0, 20.0, 2.5), atol=0.5)
    assert np.allclose(column(timeline, "rom_wrist_deviation"), -10.0, atol=0.1)
    assert np.allclose(column(timeline, "rom_palm_turn"), 0.0, atol=0.1)


def test_range_of_motion_is_read_between_the_2nd_and_98th_percentile(flexing):
    timeline, time, bent = flexing
    mcp = joint(timeline, "mcp_middle")
    low, typical, high = np.percentile(bent["mcp"], [2, 50, 98])
    assert mcp["min"] == pytest.approx(low, abs=0.5) and mcp["max"] == pytest.approx(high, abs=0.5)
    assert mcp["typical"] == pytest.approx(typical, abs=1.0) and mcp["range"] == pytest.approx(mcp["max"] - mcp["min"], abs=0.051)
    assert mcp["n"] == timeline.described["samples"] and mcp["unit"] == "deg" and mcp["series"] == "rom_mcp_middle"
    assert mcp["status"] == MEASURED and mcp["reasons"] == []
    assert mcp["label"] == rom.BY_KEY["mcp_middle"].label and mcp["definition"] == rom.BY_KEY["mcp_middle"].definition
    still = joint(timeline, "thumb_ip")
    assert (still["min"], still["max"], still["range"], still["typical"]) == (20.0, 20.0, 0.0, 20.0)
    assert [entry["key"] for entry in timeline.rom["joints"]] == [j.key for j in rom.JOINTS]
    assert any("goniometer" in note for note in timeline.rom["notes"]) and any("2nd and 98th" in note for note in timeline.rom["notes"])


def test_range_of_motion_is_also_listed_among_the_measures(flexing):
    timeline, _, _ = flexing
    listed = {m.key: m for m in timeline.measures}
    assert list(listed) == [f"rom_{j.key}_{part}" for j in rom.JOINTS for part in ("min", "max", "range")]
    for m in timeline.measures:
        assert m.group == "Range of motion" and m.value.unit == "deg" and m.definition.endswith(".") and not m.headline
    mcp = joint(timeline, "mcp_middle")
    assert listed["rom_mcp_middle_min"].value.value == mcp["min"] and listed["rom_mcp_middle_max"].value.value == mcp["max"]
    assert listed["rom_mcp_middle_range"].value.value == mcp["range"] and listed["rom_mcp_middle_range"].value.status == MEASURED
    assert listed["rom_wrist_flexion_range"].value.status == ESTIMATED


def test_wrist_angles_are_estimates_at_best(flexing):
    timeline, _, _ = flexing
    flexion = joint(timeline, "wrist_flexion")
    assert flexion["status"] == ESTIMATED and "ten degrees" in flexion["reasons"][0] and "cameras see" in flexion["reasons"][0]
    assert flexion["min"] == pytest.approx(-30.0, abs=1.0) and flexion["max"] == pytest.approx(20.0, abs=1.0)
    assert joint(timeline, "wrist_deviation")["typical"] == pytest.approx(-10.0, abs=0.1)


def test_range_of_motion_covers_the_timed_part_only():
    time, _ = shuttle()
    skeleton, _ = a_recording("right", mcp=np.where(time < 6.0, 20.0, 60.0))
    timed = curves.timeline(skeleton, a_test("BBT", [], 7.0, 11.0), {}, None)
    assert joint(timed, "mcp_index")["min"] == joint(timed, "mcp_index")["max"] == 60.0
    assert joint(timed, "mcp_index")["n"] == pytest.approx(4.0 * 30, abs=2)
    # The series itself runs the length of the recording.
    assert np.nanmedian(column(timed, "rom_mcp_index")[:150]) == pytest.approx(20.0, abs=0.01)
    moved = curves.timeline(skeleton, a_test("BBT", [], 7.0, 11.0), {"trial_start_s": 1.0, "trial_end_s": 5.0}, None)
    assert joint(moved, "mcp_index")["max"] == 20.0


def test_without_the_depth_images_the_wrist_has_no_angle_and_says_why():
    skeleton, _ = a_recording("right", mcp=30.0)
    timeline = curves.timeline(skeleton, WHOLE, {}, None)
    for key in ("wrist_flexion", "wrist_deviation"):
        entry = joint(timeline, key)
        assert entry["status"] == UNAVAILABLE and entry["min"] is None and entry["range"] is None and entry["n"] == 0
        assert "depth images were not read" in entry["reasons"][0]
        assert np.isnan(column(timeline, f"rom_{key}")).all()
    assert joint(timeline, "mcp_index")["status"] == MEASURED


def test_a_forearm_that_was_never_found_gives_no_wrist_angle_and_names_the_most_common_cause():
    skeleton, _ = a_recording("right")
    forearm = a_forearm(skeleton, "right", 10.0, outcome=rom.TOO_LITTLE)
    forearm.outcome[:20] = rom.OUT_OF_VIEW
    entry = joint(curves.timeline(skeleton, WHOLE, {}, forearm), "wrist_flexion")
    assert entry["status"] == UNAVAILABLE and entry["typical"] is None
    assert "could not be found" in entry["reasons"][0] and rom.WHY_NOT[rom.TOO_LITTLE] in entry["reasons"][0]


def test_a_forearm_found_part_of_the_time_lowers_the_trust_and_says_why_it_was_missed():
    skeleton, time = a_recording("right")
    forearm = a_forearm(skeleton, "right", 15.0)
    lost = (forearm.time > 2.0) & (forearm.time < 7.5)
    forearm.outcome[lost], forearm.axis[lost], forearm.cameras[lost] = rom.NOT_STRAIGHT, np.nan, 0
    entry = joint(curves.timeline(skeleton, WHOLE, {}, forearm), "wrist_flexion")
    assert entry["status"] == UNRELIABLE and entry["typical"] == pytest.approx(15.0, abs=0.1)
    assert "could be read for only" in entry["reasons"][0] and rom.WHY_NOT[rom.NOT_STRAIGHT] in " ".join(entry["reasons"])


def test_the_wrist_series_says_when_one_camera_saw_the_forearm():
    skeleton, _ = a_recording("right")
    entry = joint(curves.timeline(skeleton, WHOLE, {}, a_forearm(skeleton, "right", 5.0, cameras=1)), "wrist_flexion")
    assert entry["status"] == ESTIMATED and "camera sees" in entry["reasons"][0]


def test_a_hand_of_unknown_side_has_no_signed_angle_until_the_clinician_names_it():
    skeleton, _ = a_recording("right", mcp=30.0, thumb_mcp=15.0)
    skeleton.hands[0].side = "unknown"
    forearm = a_forearm(skeleton, "right", 20.0, -10.0)
    unsided = curves.timeline(skeleton, WHOLE, {}, forearm)
    for key in ("wrist_flexion", "palm_turn", "mcp_index", "pip_little", "dip_ring"):
        entry = joint(unsided, key)
        assert entry["status"] == UNAVAILABLE and "Choose the hand" in entry["reasons"][0] and entry["max"] is None
    assert joint(unsided, "thumb_mcp")["typical"] == pytest.approx(15.0, abs=0.1)
    assert joint(unsided, "wrist_deviation")["typical"] == pytest.approx(-10.0, abs=0.1)
    named = curves.timeline(skeleton, WHOLE, {"hand": "right"}, forearm)
    assert joint(named, "mcp_index")["typical"] == pytest.approx(30.0, abs=0.1)
    assert joint(named, "wrist_flexion")["typical"] == pytest.approx(20.0, abs=0.1)


@pytest.mark.parametrize("evidence", [{"shape": 0.9, "detector_label": 0.0, "agree": None}, {"shape": 0.0, "detector_label": -0.8, "agree": None}, {}])
def test_an_angle_with_a_sign_is_an_estimate_until_the_side_of_the_hand_is_settled(evidence):
    # The shape alone takes a hand whose fingers are held bent backward for the other hand, and then flexion reads as
    # extension: a side that rests on the shape or on the label alone is not enough to call a signed angle measured.
    skeleton, _ = a_recording("right", mcp=30.0, pip=20.0, web=45.0)
    skeleton.hands[0].side_evidence = evidence
    unsettled = curves.timeline(skeleton, WHOLE, {}, a_forearm(skeleton, "right", 10.0))
    for key in ("mcp_index", "pip_little", "palm_turn"):
        assert (joint(unsettled, key)["status"], joint(unsettled, key)["reasons"][0]) == (ESTIMATED, curves.SIDE_FROM_ONE_SIGN), key
        assert joint(unsettled, key)["min"] is not None
    assert curves.SIDE_FROM_ONE_SIGN in joint(unsettled, "wrist_flexion")["reasons"]
    series = {entry["key"]: entry for entry in unsettled.described["series"]}
    assert series["rom_mcp_index"]["status"] == ESTIMATED and next(m for m in unsettled.measures if m.key == "rom_mcp_index_range").value.status == ESTIMATED
    # An angle without a sign does not depend on the side.
    for key in ("thumb_mcp", "web_angle", "finger_spread", "wrist_deviation"):
        assert curves.SIDE_FROM_ONE_SIGN not in joint(unsettled, key)["reasons"], key
    assert joint(unsettled, "web_angle")["status"] == MEASURED
    # Named by the clinician, or with shape and label agreeing, the side is settled.
    for settled in (curves.timeline(skeleton, WHOLE, {"hand": "right"}, None), curves.timeline(a_recording("right", mcp=30.0, pip=20.0)[0], WHOLE, {}, None)):
        assert (joint(settled, "mcp_index")["status"], joint(settled, "palm_turn")["status"]) == (MEASURED, MEASURED)


def test_with_one_camera_finger_angles_are_not_to_be_relied_on_and_fingertip_distances_are_not_given():
    skeleton, _ = a_recording("right", state=ONE_VIEW, mcp=30.0)
    timeline = curves.timeline(skeleton, WHOLE, {}, a_forearm(skeleton, "right", 10.0, cameras=1))
    for key in ("mcp_index", "pip_middle", "dip_little", "thumb_mcp", "web_angle", "finger_spread"):
        entry = joint(timeline, key)
        assert entry["status"] == UNRELIABLE and "one camera only" in entry["reasons"][0], key
    assert joint(timeline, "mcp_index")["typical"] == pytest.approx(30.0, abs=0.1)
    assert joint(timeline, "palm_turn")["status"] == ESTIMATED and "one camera only" in " ".join(joint(timeline, "palm_turn")["reasons"])
    assert joint(timeline, "wrist_flexion")["status"] == ESTIMATED
    by_key = {entry["key"]: entry for entry in timeline.described["series"]}
    for key in ("opening", "finger_spread"):
        assert by_key[key]["status"] == UNAVAILABLE and np.isnan(column(timeline, key)).all()
    assert by_key["wrist_speed"]["status"] == ESTIMATED and by_key["tip_speed_index"]["status"] == ESTIMATED


def test_in_a_two_camera_recording_a_finger_angle_is_read_only_where_both_cameras_located_the_finger():
    skeleton, time = a_recording("right", mcp=30.0)
    hand = skeleton.hands[0]
    alone = (time > 3.0) & (time < 9.0)
    hand.state[np.ix_(alone, [6, 7, 8])] = ONE_VIEW
    hand.xyz[alone, 6] += [0.0, 0.0, -0.02]  # where one camera alone would put the joint
    timeline = curves.timeline(skeleton, WHOLE, {}, None)
    index = joint(timeline, "mcp_index")
    assert index["status"] == UNRELIABLE and index["max"] == pytest.approx(30.0, abs=0.1) and "only" in index["reasons"][0]
    grid = timeline.described["t0"] + timeline.described["dt"] * np.arange(timeline.described["samples"])
    assert np.isnan(column(timeline, "rom_mcp_index")[(grid > 3.1) & (grid < 8.9)]).all()
    assert joint(timeline, "mcp_middle")["status"] == MEASURED


def test_a_joint_hidden_from_a_camera_most_of_the_time_makes_its_angle_an_estimate():
    skeleton, _ = a_recording("right", pip=40.0)
    skeleton.hands[0].occluded[:, 7] = True
    timeline = curves.timeline(skeleton, WHOLE, {}, None)
    assert joint(timeline, "pip_index")["status"] == ESTIMATED and "hidden" in joint(timeline, "pip_index")["reasons"][0]
    assert joint(timeline, "mcp_index")["status"] == MEASURED and joint(timeline, "pip_middle")["status"] == MEASURED


def test_a_joint_that_jumps_for_a_moment_does_not_set_the_range():
    time, _ = shuttle()
    skeleton, _ = a_recording("right", pip=np.where((time > 5.0) & (time < 5.04), 110.0, 30.0))
    entry = joint(curves.timeline(skeleton, WHOLE, {}, None), "pip_index")
    assert entry["max"] == pytest.approx(30.0, abs=0.1) and entry["status"] == MEASURED
    # A joint folded further than any joint goes is a slip of the tracking, however long it lasts.
    skeleton, _ = a_recording("right", pip=np.where((time > 5.0) & (time < 7.0), 170.0, 30.0))
    timeline = curves.timeline(skeleton, WHOLE, {}, None)
    assert joint(timeline, "pip_index")["max"] == pytest.approx(30.0, abs=0.1)
    assert joint(timeline, "pip_index")["status"] == ESTIMATED and "could be read for" in joint(timeline, "pip_index")["reasons"][0]


def test_no_angle_is_read_while_the_hand_is_put_together_wrongly():
    skeleton, time = a_recording("right", mcp=30.0)
    wrong = (time > 4.0) & (time < 6.0)
    hand = skeleton.hands[0]
    # The whole hand squashed to 60% of its length along its fingers, as when a camera misjudges how far it reaches.
    hand.xyz[wrong, :, 0] = hand.xyz[wrong, :1, 0] + 0.6 * (hand.xyz[wrong, :, 0] - hand.xyz[wrong, :1, 0])
    timeline = curves.timeline(skeleton, WHOLE, {}, a_forearm(skeleton, "right", 10.0))
    grid = timeline.described["t0"] + timeline.described["dt"] * np.arange(timeline.described["samples"])
    for key in ("rom_mcp_index", "rom_wrist_flexion", "rom_palm_turn", "rom_thumb_mcp"):
        assert np.isnan(column(timeline, key)[(grid > 4.1) & (grid < 5.9)]).all(), key
        assert np.isfinite(column(timeline, key)[(grid < 3.9) | (grid > 6.1)]).all(), key


def test_a_joint_that_was_not_located_leaves_a_gap_in_its_series_and_nowhere_else():
    skeleton, time = a_recording("right", mcp=30.0, pip=20.0)
    hand = skeleton.hands[0]
    gone = (time > 4.0) & (time < 6.0)
    hand.xyz[gone, 8], hand.error_mm[gone, 8], hand.state[gone, 8] = np.nan, np.nan, MISSING
    timeline = curves.timeline(skeleton, WHOLE, {}, None)
    grid = timeline.described["t0"] + timeline.described["dt"] * np.arange(timeline.described["samples"])
    assert np.isnan(column(timeline, "rom_dip_index")[(grid > 4.1) & (grid < 5.9)]).all()
    assert np.isnan(column(timeline, "tip_speed_index")[(grid > 4.1) & (grid < 5.9)]).all()
    assert np.isfinite(column(timeline, "rom_pip_index")).all() and np.isfinite(column(timeline, "tip_speed_middle")).all()
    assert joint(timeline, "dip_index")["status"] == ESTIMATED and joint(timeline, "dip_index")["typical"] == pytest.approx(0.0, abs=0.1)


def test_the_fingertip_distances_are_those_the_hand_was_built_with():
    skeleton, _ = a_recording("right")
    timeline = curves.timeline(skeleton, WHOLE, {}, None)
    xyz = built_hand("right")[0]
    assert np.allclose(column(timeline, "opening"), 1000 * np.linalg.norm(xyz[4] - xyz[8]), atol=0.01)
    assert np.allclose(column(timeline, "finger_spread"), 1000 * np.linalg.norm(xyz[8] - xyz[20]), atol=0.01)
    # A rigid hand's fingertips move as its wrist does.
    assert np.allclose(column(timeline, "tip_speed_index"), column(timeline, "wrist_speed"), atol=1e-4, equal_nan=True)


def test_a_test_in_which_the_hand_stays_in_place_has_no_out_of_plane_series():
    skeleton, time = a_recording("right")
    timeline = curves.timeline(skeleton, a_test("FDT", [], 0.0, float(time[-1])), {}, None)
    entry = next(e for e in timeline.described["series"] if e["key"] == "out_of_plane")
    assert entry["status"] == UNAVAILABLE and "stays over the board" in entry["reasons"][0]
    assert np.isnan(column(timeline, "out_of_plane")).all()


def test_a_hand_that_could_not_be_followed_has_no_series_and_every_joint_says_why():
    timeline = curves.timeline(Skeleton3D(time=np.arange(100) / 60.0, hands=[]), None, {}, None)
    assert timeline.described == {} and timeline.values.size == 0
    assert [entry["key"] for entry in timeline.rom["joints"]] == [j.key for j in rom.JOINTS]
    assert all(entry["status"] == UNAVAILABLE and entry["reasons"] and entry["min"] is None for entry in timeline.rom["joints"])
    assert len(timeline.measures) == 3 * len(rom.JOINTS) and all(m.value.status == UNAVAILABLE for m in timeline.measures)


def test_the_forearm_is_looked_for_about_thirty_times_a_second_while_the_hand_is_in_view():
    skeleton, time = a_recording("right")
    hand = skeleton.hands[0]
    hand.xyz[:30], hand.state[:30] = np.nan, MISSING
    instants = curves.forearm_instants(time, hand)
    assert instants[0] == 30 and np.all(np.diff(instants) == 2) and instants[-1] >= len(time) - 2
    assert len(curves.forearm_instants(time, Hand3D("right", {}, np.full((len(time), 21, 3), np.nan), np.full((len(time), 21), np.nan),
                                                    np.zeros((len(time), 21), np.uint8), np.zeros((len(time), 21), bool)))) == 0


def test_a_fit_that_swings_off_the_surface_ends_without_a_forearm():
    # Three separate clumps, as depth gives when the sleeve is seen in pieces: the
    # line through the first slices' centers passes between them, so that no point
    # is left near it. Such a shape must not raise.
    rng = np.random.default_rng(459)
    clumps = [rng.normal(rng.uniform(-2.5, 2.5, 3) * 0.08 * np.array([1, 1, 0.3]), rng.uniform(0.02, 0.4) * 0.08,
                         (rng.integers(15, 80), 3)) for _ in range(rng.integers(2, 5))]
    assert rom.fit_limb(np.concatenate(clumps), np.zeros(3), 0.08) == (None, rom.TOO_LITTLE)
