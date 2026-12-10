"""3D hand reconstruction, against synthetic recordings in which every joint's position is known."""

import shutil
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad

from synthetic import ADULT_HAND_LENGTH_M, FRONT, LAYOUTS, OPEN, SIDE, WORK_CENTER, Hand, Quirks, detect, hand_shape, sway, write_recording
from ue_assess.geometry.calibrate import table_from_camera
from ue_assess.io.recording import open_recording
from ue_assess.pose.extract import Detections2D
from ue_assess.pose.fuse import (INTERPOLATED, MISSING, ONE_VIEW, SIZE_SAMPLES, TWO_VIEWS, Hand3D, Skeleton3D, _finish_track, _forget,
                                 _hands_in_frame, _hands_over_time, _join_fragments, _likelihood, _new_track, _Reading, _side_of, _Sighting,
                                 _store, _track_2d, build_skeleton, chirality, decide_side)
from ue_assess.pose.hand_models import PALM, WRIST

FPS = 60.0
# Keypoint noise per axis: the amount the error estimate itself assumes (fuse.PIXEL_SD).
PIXEL_NOISE = 1.5
# The synthetic detectors report every joint the moment a hand is shown to them, but
# a sample of the timeline next to a gap is read off between a frame with the hand
# and one without, and is lost. States are therefore checked this far inside a span.
EDGE_S = 2.5 / FPS

# build_skeleton averages over joints no model reported, which numpy remarks on.
pytestmark = pytest.mark.filterwarnings("ignore:Mean of empty slice:RuntimeWarning")


def both_cameras(truth, **how) -> dict:
    return {serial: detect(truth, serial, seed=n, **how) for n, serial in enumerate(truth.cameras)}


def error_mm(skeleton: Skeleton3D, hand: Hand3D, truth, true_hand: Hand) -> np.ndarray:
    """Distance (T, 21) in millimeters between a reconstructed hand and the true one."""
    return np.linalg.norm(hand.xyz - true_hand.joints(truth.scene_time(FRONT, skeleton.time)), axis=-1) * 1000.0


def inside(skeleton: Skeleton3D, truth, start: float, end: float) -> np.ndarray:
    """Samples of the timeline well inside a span of scene time."""
    scene_time = truth.scene_time(FRONT, skeleton.time)
    return (scene_time > start + EDGE_S) & (scene_time < end - EDGE_S)


def assert_error_estimate_is_fair(actual_mm: np.ndarray, stated_mm: np.ndarray) -> None:
    """The stated error is neither wildly optimistic nor wildly pessimistic about the actual one."""
    assert 1.0 / 3.0 < np.median(actual_mm) / np.median(stated_mm) < 3.0
    assert np.mean(actual_mm > 3.0 * stated_mm) < 0.01


@pytest.fixture(scope="module")
def scene(tmp_path_factory):
    """An open right hand moving through the working area for 2.8 s, in plain view of both cameras."""
    hand = Hand("right", sway(WORK_CENTER, (0.10, 0.09, 0.02), 3.0), **OPEN)
    truth = write_recording(tmp_path_factory.mktemp("fuse") / "rec", (hand,), frames=168, fps=FPS)
    return truth, open_recording(truth.folder)


@pytest.fixture(scope="module")
def clean(scene):
    """Both detectors on both cameras, with ordinary noise and ordinary disagreement between them."""
    truth, recording = scene
    return build_skeleton(recording.cameras, both_cameras(truth, pixel_noise=PIXEL_NOISE, disagreement_px=PIXEL_NOISE), truth.rig())


# ---------------------------------------------------------------------------
# One hand, seen throughout
# ---------------------------------------------------------------------------


def test_a_hand_present_throughout_comes_out_as_one_hand(scene, clean):
    truth, recording = scene
    assert len(clean.hands) == 1
    assert clean.rejected_s == 0.0
    assert clean.cameras_used == [FRONT, SIDE]
    # Every instant but the last, which lies beyond the last frame.
    assert clean.hands[0].present[:-1].all()


@pytest.mark.parametrize("layout", list(LAYOUTS))
@pytest.mark.parametrize("reference", [FRONT, SIDE])
def test_joints_are_placed_within_their_stated_error_wherever_the_cameras_stand_and_whichever_is_the_reference(
        layout_recording, layout, reference):
    truth = layout_recording(layout)
    rig = truth.rig(reference)
    skeleton = build_skeleton(open_recording(truth.folder).cameras, both_cameras(truth, pixel_noise=PIXEL_NOISE, disagreement_px=PIXEL_NOISE),
                              rig)
    (hand,) = skeleton.hands
    assert skeleton.cameras_used == [reference, FRONT if reference == SIDE else SIDE]
    two = hand.state == TWO_VIEWS
    # From the moment the second camera starts, every joint is seen by both.
    scene_time = truth.scene_time(reference, skeleton.time)
    assert two[(scene_time > Quirks().start_s[SIDE] + EDGE_S) & (scene_time < 4.4 - EDGE_S)].all()
    true = truth.world_from_scene(reference).apply(truth.hands[0].joints(scene_time).reshape(-1, 3)).reshape(hand.xyz.shape)
    actual = np.linalg.norm(hand.xyz - true, axis=-1)[two] * 1000.0
    # Where the two lines of sight meet at a narrow angle (27 degrees with both cameras on one side) a joint is less
    # sure along them, and the stated error says so.
    assert np.median(actual) < 3.0 and np.percentile(actual, 95) < 10.0
    assert_error_estimate_is_fair(actual, hand.error_mm[two])


def test_the_timeline_is_regular_and_spans_the_recording(scene, clean):
    truth, recording = scene
    front = recording.cameras[FRONT]
    assert np.diff(clean.time) == pytest.approx(1.0 / FPS, abs=1e-6)
    assert clean.time[0] == pytest.approx(front.color_time[0], abs=1e-6)
    assert clean.time[-1] == pytest.approx(front.color_time[-1], abs=1.0 / FPS)


def test_joints_seen_by_two_cameras_are_within_their_stated_error(scene, clean):
    truth, recording = scene
    hand = clean.hands[0]
    two = hand.state == TWO_VIEWS
    # From the moment the side camera starts, every joint is seen by both.
    assert two[inside(clean, truth, Quirks().start_s[SIDE], 2.8)].all()
    actual = error_mm(clean, hand, truth, truth.hands[0])[two]
    # 1.5 px at 0.75 m is 2 mm across each line of sight.
    assert np.median(actual) < 3.0 and np.percentile(actual, 95) < 6.0
    assert_error_estimate_is_fair(actual, hand.error_mm[two])
    # Nothing hides any joint of this hand from either camera; noise makes the odd depth reading say otherwise.
    assert hand.occluded[two].mean() < 0.01


def test_before_the_second_camera_starts_joints_come_from_one_camera_and_its_depth(scene, clean):
    truth, recording = scene
    hand = clean.hands[0]
    alone = inside(clean, truth, -1.0, Quirks().start_s[SIDE])
    assert alone.sum() >= 10
    assert (hand.state[alone] == ONE_VIEW).all()
    actual = error_mm(clean, hand, truth, truth.hands[0])[alone]
    # The depth sensor sees the skin, a ball's radius (8 mm) in front of the joint center.
    assert 5.0 < np.median(actual) < 11.0
    assert_error_estimate_is_fair(actual, hand.error_mm[alone])


@pytest.fixture(scope="module")
def one_detector(scene):
    """One detector only, and it takes the hand for a left hand."""
    truth, recording = scene
    return build_skeleton(recording.cameras, both_cameras(truth, models=("mediapipe",), pixel_noise=PIXEL_NOISE, label=-0.9), truth.rig())


def test_the_error_estimate_is_fair_with_a_single_detector_too(scene, one_detector):
    truth, recording = scene
    (hand,) = one_detector.hands
    two = hand.state == TWO_VIEWS
    assert_error_estimate_is_fair(error_mm(one_detector, hand, truth, truth.hands[0])[two], hand.error_mm[two])


def test_the_side_is_read_from_the_shape_and_agrees_with_the_detector(clean):
    hand = clean.hands[0]
    assert hand.side == "right"
    assert evidence(hand) == {"shape": 1.0, "detector_label": 0.95, "agree": True}


def test_the_shape_decides_the_side_only_when_the_detector_does_not_contradict_it(one_detector, interrupted):
    # The detector called this right hand a left one: shape and label contradict
    # each other, so the side is left for the clinician to settle.
    assert one_detector.hands[0].side == "unknown"
    assert evidence(one_detector.hands[0]) == {"shape": 1.0, "detector_label": -0.9, "agree": False}
    # No label at all: the shape decides.
    assert interrupted.hands[0].side == "right"
    assert evidence(interrupted.hands[0]) == {"shape": 1.0, "detector_label": 0.0, "agree": None}


# ---------------------------------------------------------------------------
# Losing the hand
# ---------------------------------------------------------------------------

SIDE_BLIND = (0.5, 0.8)  # the side camera's detectors lose the hand
BLINK = (1.0, 1.08)  # both cameras lose it for less than can be bridged (0.15 s)
BOTH_BLIND = (1.4, 2.1)  # both lose it for longer than a track survives (0.5 s)


@pytest.fixture(scope="module")
def interrupted(scene):
    """The hand lost in three ways, by a detector that does not say which hand it sees."""
    truth, recording = scene
    how = {"models": ("rtmpose",), "pixel_noise": PIXEL_NOISE}
    detections = {FRONT: detect(truth, FRONT, missing=(BLINK, BOTH_BLIND), seed=0, **how),
                  SIDE: detect(truth, SIDE, missing=(SIDE_BLIND, BLINK, BOTH_BLIND), seed=1, **how)}
    return build_skeleton(recording.cameras, detections, truth.rig())


def test_the_hand_stays_one_hand_through_every_interruption(interrupted):
    # The pieces before and after the long gap are joined because both are right hands by their shape.
    assert len(interrupted.hands) == 1
    assert interrupted.rejected_s == 0.0


def test_joints_seen_by_both_cameras_are_marked_so(scene, interrupted):
    truth, recording = scene
    hand = interrupted.hands[0]
    for span in ((Quirks().start_s[SIDE], SIDE_BLIND[0]), (SIDE_BLIND[1], BLINK[0]), (BLINK[1], BOTH_BLIND[0]), (BOTH_BLIND[1], 2.8)):
        during = inside(interrupted, truth, *span)
        assert during.any() and (hand.state[during] == TWO_VIEWS).all()


def test_while_one_camera_has_lost_the_hand_the_other_carries_on_alone(scene, interrupted):
    truth, recording = scene
    hand = interrupted.hands[0]
    during = inside(interrupted, truth, *SIDE_BLIND)
    assert during.sum() >= 10 and (hand.state[during] == ONE_VIEW).all()
    actual = error_mm(interrupted, hand, truth, truth.hands[0])[during]
    assert 5.0 < np.median(actual) < 11.0 and np.percentile(actual, 95) < 20.0
    assert_error_estimate_is_fair(actual, hand.error_mm[during])


def test_a_short_gap_is_bridged_and_marked_as_interpolated(scene, interrupted):
    truth, recording = scene
    hand = interrupted.hands[0]
    during = inside(interrupted, truth, BLINK[0] - EDGE_S, BLINK[1] + EDGE_S)
    assert during.sum() >= 4 and (hand.state[during] == INTERPOLATED).all()
    # A straight line across a tenth of a second of this path strays about a millimeter
    # from it; the rest is the error of the two noisy ends it is drawn between.
    actual = error_mm(interrupted, hand, truth, truth.hands[0])[during]
    assert actual.max() < 8.0
    assert_error_estimate_is_fair(actual, hand.error_mm[during])


def test_a_long_gap_stays_a_gap(scene, interrupted):
    truth, recording = scene
    hand = interrupted.hands[0]
    during = inside(interrupted, truth, *BOTH_BLIND)
    assert during.sum() >= 30
    assert (hand.state[during] == MISSING).all()
    assert np.isnan(hand.xyz[during]).all()
    assert not hand.present[during].any()


# ---------------------------------------------------------------------------
# More hands than one, and hands that are not there
# ---------------------------------------------------------------------------


def test_a_hand_seen_briefly_by_one_camera_where_the_other_sees_bare_table_is_rejected(scene):
    truth, recording = scene
    # The shape of a flat hand lying on the table well away from the real one: the kind of thing a detector
    # makes of a row of pegs. Only the front camera's detector reports it, for one second.
    on_table = hand_shape("right", bend=0.0) * [-1.0, -1.0, 1.0] + [0.75, -0.18, 0.0]
    detections = both_cameras(truth, pixel_noise=PIXEL_NOISE)
    detections[FRONT] = detect(truth, FRONT, pixel_noise=PIXEL_NOISE, phantom=(on_table, (0.8, 1.8)), seed=0)
    skeleton = build_skeleton(recording.cameras, detections, truth.rig())
    assert len(skeleton.hands) == 1
    assert skeleton.rejected_s == pytest.approx(1.0, abs=0.1)
    # The real hand is none the worse for it.
    hand = skeleton.hands[0]
    two = hand.state == TWO_VIEWS
    assert two[inside(skeleton, truth, Quirks().start_s[SIDE], 2.8)].all()
    assert np.median(error_mm(skeleton, hand, truth, truth.hands[0])[two]) < 3.0


@pytest.fixture(scope="module")
def two_hands(tmp_path_factory):
    """A right and a left hand in a loose grasp, 24 cm apart, each moving a little on its own."""
    hands = (Hand("right", sway((0.56, 0.12, 0.12), (0.03, 0.02, 0.01), 2.0)),
             Hand("left", sway((0.52, -0.12, 0.12), (0.02, 0.03, 0.01), 1.5)))
    truth = write_recording(tmp_path_factory.mktemp("two_hands") / "rec", hands, frames=78, fps=FPS)
    recording = open_recording(truth.folder)
    return truth, build_skeleton(recording.cameras, both_cameras(truth, pixel_noise=PIXEL_NOISE, disagreement_px=PIXEL_NOISE), truth.rig())


def test_two_hands_stay_two_hands(two_hands):
    truth, skeleton = two_hands
    assert len(skeleton.hands) == 2
    assert skeleton.rejected_s == 0.0
    assert sorted(hand.side for hand in skeleton.hands) == ["left", "right"]


def test_a_left_and_a_right_hand_are_told_apart_and_each_is_where_it_was(two_hands):
    truth, skeleton = two_hands
    for true_hand in truth.hands:
        (hand,) = [h for h in skeleton.hands if h.side == true_hand.side]
        sign = 1.0 if true_hand.side == "right" else -1.0
        assert evidence(hand) == {"shape": sign, "detector_label": pytest.approx(0.95 * sign), "agree": True}
        two = hand.state == TWO_VIEWS
        assert two.any(axis=1).sum() / FPS > 0.8
        assert np.median(error_mm(skeleton, hand, truth, true_hand)[two]) < 3.0


def test_a_camera_that_is_not_linked_contributes_nothing(scene):
    truth, recording = scene
    rig = truth.rig()
    rig.unlinked = [SIDE]
    rig.world_from_camera[SIDE] = table_from_camera(rig.table_plane[SIDE])
    skeleton = build_skeleton(recording.cameras, both_cameras(truth, pixel_noise=PIXEL_NOISE), rig)
    assert skeleton.cameras_used == [FRONT]
    (hand,) = skeleton.hands
    assert set(np.unique(hand.state)) <= {MISSING, ONE_VIEW}
    assert (hand.state[inside(skeleton, truth, 0.0, 2.8)] == ONE_VIEW).all()


def test_depth_images_that_cannot_be_read_are_instants_without_depth_and_are_counted(tmp_path, scene, clean):
    truth, recording = scene
    folder = shutil.copytree(truth.folder, tmp_path / "rec")
    side = open_recording(folder).cameras[SIDE]
    # The side camera's depth images of 0.3 s of the scene cut short, as a full disk or an interrupted copy leaves them.
    scene_time = truth.scene_time(SIDE, side.depth_time)
    damaged = np.flatnonzero((scene_time > 1.0) & (scene_time < 1.3))
    for j in damaged:
        side.depth_path(j).write_bytes(side.depth_path(j).read_bytes()[:200])
    skeleton = build_skeleton(open_recording(folder).cameras, both_cameras(truth, pixel_noise=PIXEL_NOISE, disagreement_px=PIXEL_NOISE),
                              truth.rig())
    assert skeleton.unreadable_depth == {SIDE: len(damaged)}
    # Two cameras place every joint of this hand without depth, so the hand is where it was without the damage.
    (hand,), (undamaged,) = skeleton.hands, clean.hands
    assert np.array_equal(hand.state, undamaged.state)
    assert np.allclose(hand.xyz, undamaged.xyz, equal_nan=True)
    skeleton.save(tmp_path / "skeleton.npz")
    assert Skeleton3D.load(tmp_path / "skeleton.npz").unreadable_depth == {SIDE: len(damaged)}


# ---------------------------------------------------------------------------
# Never taking one hand for the other
# ---------------------------------------------------------------------------


def still(place: tuple[float, float, float]):
    """A wrist path that stays where it is."""
    return lambda scene_time: np.broadcast_to(np.asarray(place, dtype=float), np.shape(scene_time) + (3,))


def to_and_fro(start: tuple[float, float, float], end: tuple[float, float, float], period_s: float):
    """A wrist path from ``start`` to ``end`` and back once every ``period_s``, fastest half-way."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)

    def position(scene_time):
        share = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.asarray(scene_time, dtype=float) / period_s)
        return start + (end - start) * share[..., None]

    return position


# A model that takes a hand for the other hand numbers its digits from the other
# side: what it reports as the thumb is the little finger, as the index finger the
# ring finger, and so on; the wrist and the middle finger keep their numbers.
OTHER_WAY_ROUND = [0, 17, 18, 19, 20, 13, 14, 15, 16, 9, 10, 11, 12, 5, 6, 7, 8, 1, 2, 3, 4]


def detect_each(truth, serial: str, *, missing: dict[int, tuple] | None = None, twice: tuple = (), mirrored: tuple = (),
                renumbered: tuple = (), seed: int = 0, **how) -> Detections2D:
    """What the detectors report when each hand is lost at times of its own.

    ``missing[n]`` lists the spans of scene time in which hand n is not reported.
    During the spans in ``twice`` the second model reports hand 0 a second time as
    well, its palm off by 0.8 of the hand's size in the picture and its fingers by
    more, the way the two models disagreed about a hand at the edge of the picture in
    a demo recording. During the spans in ``mirrored`` the first model takes hand 0
    for the other hand: it reports the mirror image of the hand in the picture,
    reflected about the line from the wrist to the middle knuckle, and the other side.
    During the spans in ``renumbered`` the first model takes hand 0 for the other hand
    the way the real detectors do: it reports the digits where they are, numbered from
    the other side (OTHER_WAY_ROUND), and the other side.
    """
    missing = missing or {}
    alone = [detect(replace(truth, hands=(hand,)), serial, missing=missing.get(n, ()), seed=10 * seed + n, **how) for n, hand in enumerate(truth.hands)]
    first = alone[0]
    scene_time = truth.scene_time(serial, first.time)
    doubled = np.array([any(a <= t < b for a, b in twice) for t in scene_time])
    flipped = np.array([any(a <= t < b for a, b in mirrored) for t in scene_time])
    turned = np.array([any(a <= t < b for a, b in renumbered) for t in scene_time])
    rng = np.random.default_rng(seed)
    keypoints = {m: np.full_like(first.keypoints[m], np.nan) for m in first.models}
    scores = {m: np.zeros_like(first.scores[m]) for m in first.models}
    handedness = {m: np.zeros_like(first.handedness[m]) for m in first.models}
    for m, model in enumerate(first.models):
        for k in range(len(first.time)):
            reports = [(a.keypoints[model][k, 0], a.handedness[model][k, 0]) for a in alone if np.isfinite(a.keypoints[model][k, 0]).all()]
            if m == 0 and flipped[k] and np.isfinite(first.keypoints[model][k, 0]).all():
                kp = first.keypoints[model][k, 0]
                axis = (kp[9] - kp[0]) / np.linalg.norm(kp[9] - kp[0])
                along = (kp - kp[0]) @ axis
                reports[0] = (2.0 * (kp[0] + along[:, None] * axis) - kp, -first.handedness[model][k, 0])
            if m == 0 and turned[k] and np.isfinite(first.keypoints[model][k, 0]).all():
                reports[0] = (first.keypoints[model][k, 0][OTHER_WAY_ROUND], -first.handedness[model][k, 0])
            if m == 1 and doubled[k] and np.isfinite(first.keypoints[model][k, 0]).all():
                kp = first.keypoints[model][k, 0]
                size = np.linalg.norm(kp[list(PALM)][:, None] - kp[list(PALM)][None], axis=-1).max()
                off = np.full((21, 2), [0.0, 1.5 * size])
                off[list(PALM)] = [0.8 * size, 0.0]
                reports.append((kp + off, 0.0))
            for slot, i in enumerate(rng.permutation(len(reports))):
                keypoints[model][k, slot], handedness[model][k, slot] = reports[i]
                scores[model][k, slot] = 1.0
    return replace(first, keypoints=keypoints, scores=scores, handedness=handedness)


def true_hands_followed(skeleton: Skeleton3D, truth) -> list[int]:
    """The true hand each hand found is on, which has to be one true hand at every instant it is present.

    A hand found is on a true hand where its palm center is nearer to that hand's
    than to any other's.
    """
    scene_time = truth.scene_time(FRONT, skeleton.time)
    true_palms = np.stack([hand.joints(scene_time)[:, list(PALM)].mean(axis=1) for hand in truth.hands])
    followed = []
    for hand in skeleton.hands:
        with np.errstate(invalid="ignore"):
            palm = np.nanmean(np.where((hand.state != MISSING)[..., None], hand.xyz, np.nan)[:, list(PALM)], axis=1)
        apart = np.linalg.norm(true_palms[:, hand.present] - palm[hand.present], axis=-1)
        nearest = apart.argmin(axis=0)
        assert (nearest == nearest[0]).all(), f"a {hand.side} hand is on hand {nearest[0]} and on another one"
        followed.append(int(nearest[0]))
    return followed


def assert_each_hand_is_one_hand(skeleton: Skeleton3D, truth, reported: list[np.ndarray]) -> None:
    """Every hand found stays on one true hand (``true_hands_followed``), and every true hand is found as one hand.

    Each true hand must be present as its one hand found at nearly every instant it
    was reported (``reported[n]``, per sample of the timeline), all but the samples
    next to the edges of a gap.
    """
    followed = true_hands_followed(skeleton, truth)
    assert sorted(followed) == list(range(len(truth.hands)))
    for n, hand in zip(followed, skeleton.hands):
        assert hand.present[reported[n]].mean() > 0.95


# A hand rests beside the apparatus while the other goes to and fro beside it, at up
# to 1 m/s, an ordinary pace in the Box and Blocks Test. At the near end of each trip
# its palm passes 8 cm from the resting one's, at the far end 28 cm.
RESTING = (0.52, -0.12, 0.10)
NEAR, FAR = (0.55, -0.06, 0.12), (0.55, 0.15, 0.12)
TRIP_S = 0.6
# Each scene time is the middle of a span; the working hand is nearest to the resting
# one at 0.3, 0.9, 1.5 and 2.1 s, farthest at 0.6, 1.2 and 1.8 s.
LOST_ONE_FRAME = {0: (0.3,), 1: (1.5,)}  # each hand once, while they are nearest to each other
LOST_FRAMES = {0: (0.9,), 1: (2.1,)}  # each hand for 0.15 s, again while they are nearest
LOST_BOTH = 1.2  # both at once for 0.15 s


def lost(fps: float) -> dict[int, tuple]:
    """The spans in which each hand of the pair is not reported."""
    return {n: tuple((t - 0.5 / fps, t + 0.5 / fps) for t in LOST_ONE_FRAME[n]) + tuple((t - 0.075, t + 0.075) for t in (*LOST_FRAMES[n], LOST_BOTH))
            for n in (0, 1)}


def reported(skeleton: Skeleton3D, truth, spans: dict[int, tuple], edge_s: float) -> list[np.ndarray]:
    """Per hand, the samples of the timeline at which it was reported, those within ``edge_s`` of a gap left out."""
    scene_time = truth.scene_time(FRONT, skeleton.time)
    return [inside(skeleton, truth, -1.0, 2.4) & ~np.any([(scene_time > a - edge_s) & (scene_time < b + edge_s) for a, b in spans.get(n, ())] or [np.zeros(len(scene_time), bool)], axis=0)
            for n in range(len(truth.hands))]


def one_or_two_cameras(truth, fps: float, cameras: int, **how):
    """The skeleton of a scene as two cameras see it, or as the front camera sees it alone, the way a one-camera recording does."""
    rig = truth.rig()
    if cameras == 1:
        rig.unlinked = [SIDE]
        rig.world_from_camera[SIDE] = table_from_camera(rig.table_plane[SIDE])
    detections = {serial: detect_each(truth, serial, seed=n, pixel_noise=PIXEL_NOISE, **how) for n, serial in enumerate(truth.cameras)}
    return build_skeleton(open_recording(truth.folder).cameras, detections, rig)


SPEEDS = pytest.mark.parametrize("fps, cameras", [(30.0, 1), (60.0, 2)], ids=["30 fps one camera", "60 fps two cameras"])


@pytest.fixture(scope="module", params=[(30.0, 1), (60.0, 2)], ids=["30 fps one camera", "60 fps two cameras"])
def pair(request, tmp_path_factory):
    fps, cameras = request.param
    hands = (Hand("right", to_and_fro(FAR, NEAR, TRIP_S)), Hand("left", still(RESTING)))
    truth = write_recording(tmp_path_factory.mktemp("pair") / "rec", hands, frames=round(2.4 * fps), fps=fps)
    return truth, fps, cameras


def test_two_hands_stay_two_hands_when_each_is_lost_for_a_frame_or_several(pair):
    truth, fps, cameras = pair
    spans = lost(fps)
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans)
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))


def test_a_track_does_not_take_the_other_hand_while_its_own_is_lost(pair):
    truth, fps, cameras = pair
    # The resting hand is lost for 0.75 s, and found again while the working hand is
    # lost for 0.15 s.
    spans = {1: ((0.35, 1.1),), 0: ((1.05, 1.2),)}
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans)
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))


def test_a_hand_passing_close_to_a_resting_one_stays_itself(pair):
    truth, fps, cameras = pair
    skeleton = one_or_two_cameras(truth, fps, cameras)
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, {}, 0.0))
    # Neither of them was lost, so neither track has a gap.
    for hand in skeleton.hands:
        assert hand.present[inside(skeleton, truth, Quirks().start_s[SIDE] if cameras == 2 else 0.0, 2.4)].all()


def test_a_hand_detected_twice_is_one_hand(pair):
    truth, fps, cameras = pair
    # The working hand is reported twice for a tenth of a second while the resting one,
    # lost for 0.75 s, is about to be found again.
    spans = {1: ((0.35, 1.1),)}
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans, twice=((0.95, 1.05),))
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))


def test_a_hand_the_detector_takes_for_the_other_hand_for_a_while_stays_one_hand(pair):
    truth, fps, cameras = pair
    # For half a second the first model reports the working hand's mirror image, and
    # the hand is lost for a frame as that begins and as it ends, so that those
    # frames are followed as a piece of their own.
    spans = {0: ((0.5 - 0.5 / fps, 0.5 + 0.5 / fps), (1.0 - 0.5 / fps, 1.0 + 0.5 / fps))}
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans, mirrored=((0.5, 1.0),))
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))
    assert sorted(hand.side for hand in skeleton.hands) == ["left", "right"]


# The fingertips that a model numbering the digits from the other side puts on
# another finger: the thumb, index, ring and little fingertips.
SWAPPED_TIPS = [4, 8, 16, 20]


@pytest.fixture(scope="module", params=[(30.0, 1), (60.0, 2)], ids=["30 fps one camera", "60 fps two cameras"])
def working_hand(request, tmp_path_factory):
    """The working hand of pair without the resting one."""
    fps, cameras = request.param
    truth = write_recording(tmp_path_factory.mktemp("alone") / "rec", (Hand("right", to_and_fro(FAR, NEAR, TRIP_S)),), frames=round(2.4 * fps), fps=fps)
    return truth, fps, cameras


@pytest.mark.parametrize("lost_around", [False, True], ids=["seen throughout", "lost a frame before and after"])
def test_a_hand_one_model_numbers_from_the_other_side_is_taken_from_the_other_model(working_hand, lost_around):
    truth, fps, cameras = working_hand
    # For half a second the first model numbers the hand's digits from the other side.
    # The mean of the two models would put each of those fingertips between two real
    # ones, 2 to 5 cm from where it is. When the hand is lost for a frame as that
    # begins and as it ends, the hand's track in a camera has no frame in which the
    # two models agree, and only the hand's whole track tells.
    span = (0.5, 1.0)
    spans = {0: tuple((t - 0.5 / fps, t + 0.5 / fps) for t in span)} if lost_around else {}
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans, renumbered=(span,))
    (hand,) = skeleton.hands
    assert hand.side == "right"
    during = inside(skeleton, truth, *span) & reported(skeleton, truth, spans, 1.5 / fps)[0]
    assert hand.present[during].all()
    # One camera's depth misses some fingertips of this hand anyway (13% of these
    # instants without the renumbering). Where the fingertips are found, they are where
    # they are, as closely as anywhere else (see the tests of one camera and its depth
    # above, and of two cameras).
    found = hand.state[during][:, SWAPPED_TIPS] != MISSING
    assert found.mean() > 0.8
    assert np.median(error_mm(skeleton, hand, truth, truth.hands[0])[during][:, SWAPPED_TIPS][found]) < 11.0


@SPEEDS
def test_a_fast_movement_stays_one_track(tmp_path, fps, cameras):
    # Across the working area at up to 2.5 m/s, close to the fastest the adult of the
    # demo recordings moved: 8 cm, more than the hand's length, from one frame to the next at 30 fps.
    hand = Hand("right", to_and_fro((0.62, 0.18, 0.12), (0.50, -0.12, 0.12), 0.4))
    truth = write_recording(tmp_path / "rec", (hand,), frames=round(1.2 * fps), fps=fps)
    skeleton = one_or_two_cameras(truth, fps, cameras)
    assert len(skeleton.hands) == 1
    assert skeleton.hands[0].present[inside(skeleton, truth, Quirks().start_s[SIDE] if cameras == 2 else 0.0, 1.2)].all()


# Wrist to middle knuckle of a hand 10 cm long from the wrist to the tip of the
# middle finger, as a 4-year-old's is: the middle finger of the synthetic hand,
# straight, measures 1.27 of this.
CHILD_HAND_M = 0.044


def side_by_side(length_m: float, apart_m: float) -> tuple[Hand, Hand]:
    """A right and a left hand lying still beside each other, their palm centers ``apart_m`` apart."""
    right = Hand("right", still((0.55, 0.0, 0.08)), length_m=length_m)
    palm = right.joints(np.zeros(1))[0, list(PALM)].mean(axis=0)
    mirrored = Hand("left", still((0.55, 0.0, 0.08)), length_m=length_m).joints(np.zeros(1))[0, list(PALM)].mean(axis=0)
    return right, Hand("left", still(tuple(np.array([0.55, -apart_m, 0.08]) + palm - mirrored)), length_m=length_m)


@SPEEDS
@pytest.mark.parametrize("apart_m", [0.04, 0.05])
def test_a_small_child_s_two_hands_side_by_side_stay_two_hands(tmp_path, fps, cameras, apart_m):
    # A 4-year-old's hands lie side by side, their palm centers 4 or 5 cm apart: one
    # steadies the board while the other waits. Two adult hands are never that close
    # without overlapping.
    truth = write_recording(tmp_path / "rec", side_by_side(CHILD_HAND_M, apart_m), frames=round(1.5 * fps), fps=fps)
    skeleton = one_or_two_cameras(truth, fps, cameras)
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, {}, 0.0))


def test_a_small_child_s_two_hands_seen_one_by_each_camera_are_not_taken_for_one(tmp_path):
    # The same hands 5 cm apart, at 60 frames a second. For most of a second each
    # camera's detectors miss one of them, a different one in each camera: there is
    # nothing to match between the two cameras, and the depth sensors put the hand each
    # camera sees closer to the other camera's than two adult hands can be. (4 cm apart,
    # the two palms overlap in the side camera's picture, 0.65 of their span apart, and
    # are taken for one hand there in half of the frames.)
    fps = 60.0
    truth = write_recording(tmp_path / "rec", side_by_side(CHILD_HAND_M, 0.05), frames=round(1.5 * fps), fps=fps)
    spans = {FRONT: {1: ((0.4, 1.2),)}, SIDE: {0: ((0.4, 1.2),)}}
    detections = {serial: detect_each(truth, serial, missing=spans[serial], seed=n, pixel_noise=PIXEL_NOISE) for n, serial in enumerate(truth.cameras)}
    skeleton = build_skeleton(open_recording(truth.folder).cameras, detections, truth.rig())
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, {}, 0.0))


def span_of(length_m: float) -> float:
    """The largest distance between two palm joints of the synthetic hand of that length."""
    palm = hand_shape("right", length_m)[list(PALM)]
    return float(np.linalg.norm(palm[:, None] - palm[None], axis=-1).max())


@SPEEDS
@pytest.mark.parametrize("length_m", [ADULT_HAND_LENGTH_M, CHILD_HAND_M], ids=["adult", "4-year-old"])
def test_the_size_of_the_hands_is_measured_whichever_way_they_point(tmp_path, fps, cameras, length_m):
    # The working hand's fingers point at camera FRONT, which alone sees the line
    # from its wrist to its knuckles end on and its depth readings of the wrist and
    # the knuckles one behind the other.
    hands = (Hand("right", to_and_fro(FAR, NEAR, TRIP_S), length_m=length_m), Hand("left", still(RESTING), length_m=length_m))
    truth = write_recording(tmp_path / "rec", hands, frames=round(1.2 * fps), fps=fps)
    skeleton = one_or_two_cameras(truth, fps, cameras)
    assert skeleton.hand_size_m == pytest.approx(span_of(length_m), rel=0.1)
    assert skeleton.hand_size_from["reconstructions"] > fps


def test_a_hand_whose_wrist_and_middle_knuckle_get_no_depth_reading_is_still_followed(tmp_path):
    # One camera at 30 frames a second, whose two models both put the wrist and the
    # middle knuckle off the hand, on bare table 200 px to the side (four times the
    # hand's span in that picture), so that the depth read there is the table's and is
    # discarded: no reconstruction of the hand has either joint.
    fps = 30.0
    truth = write_recording(tmp_path / "rec", (Hand("right", sway(WORK_CENTER, (0.10, 0.09, 0.02), 3.0), **OPEN),), frames=round(1.5 * fps), fps=fps)
    rig = truth.rig()
    rig.unlinked = [SIDE]
    rig.world_from_camera[SIDE] = table_from_camera(rig.table_plane[SIDE])
    detections = both_cameras(truth, pixel_noise=PIXEL_NOISE)
    for keypoints in detections[FRONT].keypoints.values():
        keypoints[:, :, [WRIST, 9]] -= [200.0, 0.0]
    skeleton = build_skeleton(open_recording(truth.folder).cameras, detections, rig)
    (hand,) = skeleton.hands
    assert not (hand.state[:, [WRIST, 9]] != MISSING).any()
    assert hand.present[inside(skeleton, truth, 0.0, 1.5)].all()


def detections_while(fps: float, shown: range) -> Detections2D:
    """One camera's detections over 20 frames, of a still hand reported by both models in the frames ``shown`` only."""
    found = hand_shape("right")[:, :2] * 1000.0 + [300.0, 300.0]
    keypoints = {m: np.full((20, 4, 21, 2), np.nan) for m in ("mediapipe", "rtmpose")}
    for m in keypoints:
        keypoints[m][list(shown), 0] = found
    return Detections2D(time=np.arange(20) / fps, frame=np.arange(20), keypoints=keypoints, scores={m: np.ones((20, 4, 21)) for m in keypoints},
                        handedness={m: np.zeros((20, 4)) for m in keypoints}, unreadable=np.zeros(20, bool))


@pytest.mark.parametrize("fps", [30.0, 60.0])
def test_a_hand_reported_for_a_moment_counts_by_the_time_it_was_seen(fps):
    # A detector's flash of a hand that is not there lasts no longer at 60 frames a
    # second than at 30: one seen from a first frame to a last a thirtieth of a second
    # later is noise at either rate, one seen over a fifteenth of a second is not.
    assert _track_2d(detections_while(fps, range(5, 6 + round(fps / 30)))) == []
    (track,) = _track_2d(detections_while(fps, range(5, 6 + round(fps / 15))))
    assert track.frames == list(range(5, 6 + round(fps / 15)))


def picture(**detections: list[np.ndarray]) -> Detections2D:
    """One frame in which each model named reports the given detections (each 21, 2), and no left or right."""
    keypoints = {m: np.full((1, 4, 21, 2), np.nan) for m in detections}
    for m, found in detections.items():
        keypoints[m][0, :len(found)] = found
    return Detections2D(time=np.zeros(1), frame=np.zeros(1, int), keypoints=keypoints, scores={m: np.ones((1, 4, 21)) for m in detections},
                        handedness={m: np.zeros((1, 4)) for m in detections}, unreadable=np.zeros(1, bool))


def two_hands_touching() -> tuple[np.ndarray, np.ndarray, float]:
    """Two hands side by side in a picture, their palm centers 0.8 of their span apart, as touching hands are, and the span (pixels)."""
    first = hand_shape("right")[:, :2] * 1000.0 + [300.0, 300.0]
    span = float(np.linalg.norm(first[list(PALM)][:, None] - first[list(PALM)][None], axis=-1).max())
    return first, first + [0.8 * span, 0.0], span


def test_each_model_s_detection_joins_the_hand_it_is_plainly_nearest_to():
    # The second model places the second hand's palm a quarter of its span toward the
    # first hand: within reach of both hands, and plainly nearer its own.
    first, second, span = two_hands_touching()
    displaced = second - [0.25 * span, 0.0]
    hands = [kp for kp, _ in _hands_in_frame(picture(mediapipe=[first, second], rtmpose=[displaced]), 0)]
    assert len(hands) == 2
    assert np.isnan(hands[0][1]).all()
    assert np.array_equal(hands[1], np.stack([second, displaced]))


def test_a_detection_two_hands_could_equally_take_joins_neither():
    first, second, span = two_hands_touching()
    hands = [kp for kp, _ in _hands_in_frame(picture(mediapipe=[first, second], rtmpose=[(first + second) / 2.0]), 0)]
    assert len(hands) == 2
    assert all(np.isnan(kp[1]).all() for kp in hands)


def flickering(det: Detections2D, truth, serial: str, joints: np.ndarray, spans: tuple) -> Detections2D:
    """``det`` with a hand that is not there (joint positions (21, 3) in the world) reported by the first model during ``spans`` of scene time."""
    model = det.models[0]
    keypoints, scores = det.keypoints[model].copy(), det.scores[model].copy()
    scene_time = truth.scene_time(serial, det.time)
    for k in np.flatnonzero([any(a <= t < b for a, b in spans) for t in scene_time]):
        slot = int(np.isfinite(keypoints[k]).all(axis=(1, 2)).sum())
        keypoints[k, slot], scores[k, slot] = truth.cameras[serial].color.project(joints), 1.0
    return replace(det, keypoints={**det.keypoints, model: keypoints}, scores={**det.scores, model: scores})


@pytest.mark.parametrize("other_hand", [False, True], ids=["no other hand", "after the other hand left"])
def test_a_false_hand_that_comes_and_goes_is_rejected_however_long_it_keeps_coming_back(tmp_path, other_hand):
    # From 3.6 s on, the front camera's detector takes a row of pegs for a hand for
    # 0.3 s in every 0.9 s, 3.9 s in all, where the side camera sees bare table. Each
    # time it is a false hand by itself, and it still is when the pieces are put
    # together, or put into the left hand, which rested on the table until 3 s and left.
    fps = 30.0
    hands = (Hand("right", sway(WORK_CENTER, (0.10, 0.09, 0.02), 3.0), **OPEN),) + ((Hand("left", still(RESTING)),) if other_hand else ())
    truth = write_recording(tmp_path / "rec", hands, frames=round(15.0 * fps), fps=fps)
    gone = {1: ((3.0, 16.0),)} if other_hand else {}
    detections = {serial: detect_each(truth, serial, missing=gone, seed=n, pixel_noise=PIXEL_NOISE) for n, serial in enumerate(truth.cameras)}
    on_table = hand_shape("right", bend=0.0) * [-1.0, -1.0, 1.0] + [0.75, -0.18, 0.0]
    flickers = tuple((t, t + 0.3) for t in np.arange(3.6, 15.0, 0.9))
    detections[FRONT] = flickering(detections[FRONT], truth, FRONT, on_table, flickers)
    skeleton = build_skeleton(open_recording(truth.folder).cameras, detections, truth.rig())
    assert sorted(hand.side for hand in skeleton.hands) == (["left", "right"] if other_hand else ["right"])
    # Every flicker is rejected, but for the sample at each end that is read off between
    # a frame with it and one without.
    assert len(flickers) * (0.3 - 2.0 / fps) <= skeleton.rejected_s <= len(flickers) * 0.3
    if other_hand:
        (left,) = [hand for hand in skeleton.hands if hand.side == "left"]
        assert not left.present[truth.scene_time(FRONT, skeleton.time) > 3.0 + EDGE_S].any()


# ---------------------------------------------------------------------------
# Which hand it is over time
# ---------------------------------------------------------------------------


def test_a_track_does_not_take_a_hand_first_found_as_its_own_is_lost(pair):
    truth, fps, cameras = pair
    # The resting hand is first reported at 0.9 s, as the working hand comes nearest
    # to it (their palms 8 cm apart) and is lost for three and a half frames: a
    # camera's track of the working hand goes over to the resting hand there. The
    # working hand found again a moment later is the rival that tells.
    spans = {1: ((-1.0, 0.9),), 0: ((0.9, 0.9 + 3.5 / fps),)}
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans)
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))


@SPEEDS
def test_a_piece_that_could_continue_either_hand_is_given_to_neither(tmp_path, fps, cameras):
    # No detector names a side. The working hand is lost from 1.0 to 1.3 s; the resting
    # hand, never seen before, is first found at 1.1 s, 12 cm from where the working
    # hand was lost, and stays. Seen by one camera, where the working hand turns up
    # again does not say plainly which of the two its first piece belongs to, and that
    # piece is not assigned to the resting hand. (Two cameras distinguish the sides by shape.)
    hands = (Hand("right", to_and_fro(FAR, NEAR, TRIP_S)), Hand("left", still(RESTING)))
    truth = write_recording(tmp_path / "rec", hands, frames=round(2.4 * fps), fps=fps)
    spans = {0: ((1.0, 1.3),), 1: ((-1.0, 1.1),)}
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans, models=("rtmpose",))
    true_hands_followed(skeleton, truth)


@SPEEDS
def test_a_hand_found_again_after_going_elsewhere_keeps_what_it_did_in_between(tmp_path, fps, cameras):
    # The working hand is lost for 0.15 s twice, while it moves fastest, on its way out
    # and on its way back: where it is found the second time is where it was lost the
    # first time, and joining those two pieces would leave out the trip in between.
    hands = (Hand("right", to_and_fro(FAR, NEAR, TRIP_S)), Hand("left", still(RESTING)))
    truth = write_recording(tmp_path / "rec", hands, frames=round(2.4 * fps), fps=fps)
    spans = {0: ((0.375, 0.525), (0.675, 0.825))}
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans)
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))


def test_an_adult_s_hand_is_not_taken_for_a_child_s(tmp_path):
    # Two cameras at 60 frames a second. A 4-year-old's right hand works until 1.0 s
    # and is then out of view; from 1.6 s an adult's right hand, the therapist's,
    # reaches in beside where the child's had been: the same side, and within reach of
    # it by then. Their sizes, measured by the two cameras, distinguish them.
    fps = 60.0
    child = Hand("right", to_and_fro(FAR, NEAR, TRIP_S), length_m=CHILD_HAND_M)
    adult = Hand("right", to_and_fro(tuple(np.add(FAR, (0.04, 0.0, 0.0))), tuple(np.add(NEAR, (0.04, 0.0, 0.0))), TRIP_S))
    truth = write_recording(tmp_path / "rec", (child, adult), frames=round(2.6 * fps), fps=fps)
    spans = {0: ((1.0, 9.0),), 1: ((-1.0, 1.6),)}
    detections = {serial: detect_each(truth, serial, missing=spans, seed=n, pixel_noise=PIXEL_NOISE) for n, serial in enumerate(truth.cameras)}
    skeleton = build_skeleton(open_recording(truth.folder).cameras, detections, truth.rig())
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))
    # Each hand's measured size: the adult's span is 1.6 times the child's.
    (child_found,), (adult_found,) = ([h for h in skeleton.hands if h.size_m == size] for size in sorted(h.size_m for h in skeleton.hands))
    assert child_found.size_m == pytest.approx(span_of(CHILD_HAND_M), rel=0.1)
    assert adult_found.size_m == pytest.approx(span_of(ADULT_HAND_LENGTH_M), rel=0.1)


def test_the_labels_of_sightings_found_false_do_not_count_toward_the_side():
    # A track holds a right hand for 10 instants and, for 30 more, a detector's false
    # hand labeled left that the other camera did not confirm. Once those are removed,
    # only the right hand's labels speak.
    def sighting(label: float) -> _Sighting:
        return _Sighting(np.zeros((21, 3)), np.ones(21), np.full(21, ONE_VIEW, np.uint8), np.zeros(21, bool), {}, [label], False, 0.08,
                         frozenset({(0, 0)}))

    track = _new_track(40)
    for k in range(40):
        _store(track, k, sighting(0.9 if k < 10 else -0.9))
    _forget(track, np.arange(40) >= 10)
    side, evidence = _side_of(track)
    assert side == "right" and evidence["label_votes"] == 10


def rest_then_move(points, moves):
    """A wrist path that rests at each of ``points`` in turn, and moves on to the next during each (start, end) of ``moves``, fastest half-way."""
    points = np.asarray(points, dtype=float)

    def position(scene_time):
        scene_time = np.asarray(scene_time, dtype=float)
        out = np.broadcast_to(points[0], scene_time.shape + (3,)).copy()
        for (start, end), here, there in zip(moves, points[:-1], points[1:]):
            share = 0.5 - 0.5 * np.cos(np.pi * np.clip((scene_time - start) / (end - start), 0.0, 1.0))
            out = np.where((scene_time >= start)[..., None], here + (there - here) * share[..., None], out)
        return out

    return position


def away(path, spans, place=(0.56, 0.0, -0.4)):
    """``path``, but under the table, out of both cameras' view, during ``spans`` of scene time."""
    def position(scene_time):
        scene_time = np.asarray(scene_time, dtype=float)
        gone = np.zeros(scene_time.shape, bool)
        for start, end in spans:
            gone |= (scene_time >= start) & (scene_time < end)
        return np.where(gone[..., None], np.asarray(place, dtype=float), path(scene_time))

    return position


# A child's working hand going to and fro, passing 5 cm (palm centers) from its other
# hand resting at CHILD_REST at the near end of each trip.
CHILD_FAR, CHILD_NEAR, CHILD_REST = (0.55, 0.10, 0.08), (0.55, -0.02, 0.08), (0.53, -0.06, 0.07)


@SPEEDS
def test_a_slow_hand_that_moves_quickly_while_lost_stays_one_track(tmp_path, fps, cameras):
    # A 4-year-old's hand creeps at 1 cm/s, then moves 12 cm in a quarter of a second
    # while the detectors lose it (1.02 to 1.23 s), then creeps on: faster than it was
    # ever seen to move, and still the same hand. No other hand anywhere.
    path = rest_then_move([CHILD_FAR, np.add(CHILD_FAR, (0.0, 0.01, 0.0)), np.add(CHILD_NEAR, (0.0, 0.01, 0.0)), CHILD_NEAR],
                          [(0.0, 1.0), (1.0, 1.25), (1.25, 2.5)])
    truth = write_recording(tmp_path / "rec", (Hand("right", path, length_m=CHILD_HAND_M),), frames=round(2.5 * fps), fps=fps)
    skeleton = one_or_two_cameras(truth, fps, cameras, missing={0: ((1.02, 1.23),)})
    assert len(skeleton.hands) == 1


def test_a_trembling_hand_lost_for_a_frame_now_and_then_stays_one_track(tmp_path):
    # Two cameras at 60 frames a second. A 4-year-old's working hand drifts to and fro
    # with a tremor of 15 mm at 6 Hz, faster from instant to instant than over a tenth of
    # a second, and is lost for a frame five times; its other hand rests beside it.
    fps = 60.0
    drift = to_and_fro(CHILD_FAR, CHILD_NEAR, 2.0)
    axis = np.array([0.3, 1.0, 0.4]) / np.linalg.norm([0.3, 1.0, 0.4])
    hands = (Hand("right", lambda t: drift(t) + 0.015 * np.sin(2.0 * np.pi * 6.0 * np.asarray(t, float))[..., None] * axis, length_m=CHILD_HAND_M),
             Hand("left", still(CHILD_REST), length_m=CHILD_HAND_M))
    truth = write_recording(tmp_path / "rec", hands, frames=round(2.4 * fps), fps=fps)
    spans = {0: tuple((t - 0.5 / fps, t + 0.5 / fps) for t in (0.43, 0.81, 1.27, 1.66, 2.05))}
    skeleton = one_or_two_cameras(truth, fps, 2, missing=spans)
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))


def test_a_hand_found_only_in_short_bursts_is_still_a_hand(tmp_path):
    # One camera at 30 frames a second finds a 4-year-old's moving hand in 4 frames out of
    # every 6: no stretch of it is followed for as long as a bridged gap lasts.
    fps = 30.0
    truth = write_recording(tmp_path / "rec", (Hand("right", to_and_fro(CHILD_FAR, CHILD_NEAR, 1.2), length_m=CHILD_HAND_M),),
                            frames=round(2.4 * fps), fps=fps)
    spans = {0: tuple((t + 4 / fps, t + 6 / fps) for t in np.arange(0.0, 3.0, 6 / fps))}
    skeleton = one_or_two_cameras(truth, fps, 1, missing=spans)
    assert len(skeleton.hands) == 1


@SPEEDS
def test_two_still_hands_found_again_in_each_other_s_place_keep_their_sides(tmp_path, fps, cameras):
    # Both of a child's hands rest 12 cm apart, are lost together for 0.6 s while they
    # change places, and rest again. The detector names each hand's side throughout.
    a, b = np.array([0.55, 0.06, 0.08]), np.array([0.55, -0.06, 0.08])
    moves = [(0.0, 0.8), (0.8, 1.4), (1.4, 2.4)]
    up = np.array([0.0, 0.0, 0.03])
    hands = (Hand("right", rest_then_move([a, a, b, b], moves), length_m=CHILD_HAND_M),
             Hand("left", rest_then_move([b + up, b + up, a + up, a + up], moves), length_m=CHILD_HAND_M))
    truth = write_recording(tmp_path / "rec", hands, frames=round(2.4 * fps), fps=fps)
    spans = {0: ((0.8, 1.4),), 1: ((0.8, 1.4),)}
    skeleton = one_or_two_cameras(truth, fps, cameras, missing=spans)
    assert len(skeleton.hands) == 2
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))


def test_an_adult_s_hand_handing_a_peg_is_not_taken_for_the_child_s(tmp_path):
    # Two cameras at 60 frames a second. A 4-year-old's right hand works until 1.0 s and
    # is out of view until 2.2 s; a therapist's right hand comes in for 0.3 s (1.5 to
    # 1.8 s), just above where the child's hand was, to hand a peg back: too briefly for
    # its size to be measured as often as over a longer stay, but plainly an adult's.
    fps = 60.0
    child = Hand("right", away(to_and_fro(CHILD_FAR, CHILD_NEAR, 0.6), [(1.0, 2.2)]), length_m=CHILD_HAND_M)
    adult = Hand("right", away(still(tuple(np.add(CHILD_NEAR, (0.02, 0.03, 0.05)))), [(-1.0, 1.5), (1.8, 9.0)]), length_m=0.08)
    truth = write_recording(tmp_path / "rec", (child, adult), frames=round(3.2 * fps), fps=fps)
    spans = {0: ((1.0, 2.2),), 1: ((-1.0, 1.5), (1.8, 9.0))}
    detections = {serial: detect_each(truth, serial, missing=spans, seed=n, pixel_noise=PIXEL_NOISE) for n, serial in enumerate(truth.cameras)}
    skeleton = build_skeleton(open_recording(truth.folder).cameras, detections, truth.rig())
    # The adult's 0.3 s may be dropped as too short to be a hand; it must not be in the child's track.
    scene_time = truth.scene_time(FRONT, skeleton.time)
    child_found = max(skeleton.hands, key=lambda h: h.present.sum())
    assert not child_found.present[(scene_time > 1.5) & (scene_time < 1.8)].any()
    assert child_found.present[(scene_time > 2.2 + EDGE_S) & (scene_time < 3.0)].all()


def test_a_child_s_hands_are_judged_by_their_own_size_with_an_adult_s_hands_in_view(tmp_path):
    # Two cameras at 60 frames a second. A 4-year-old's working hand goes to and fro and
    # passes 5 cm from its other hand, resting; a therapist steadies the board with both
    # hands, so that half of the hands found are an adult's and the recording's span lies
    # between the two people's. The working hand is lost for three frames at 0.9 s, as it
    # comes nearest to the resting one.
    fps = 60.0
    hands = (Hand("right", to_and_fro(CHILD_FAR, CHILD_NEAR, 1.2), length_m=CHILD_HAND_M), Hand("left", still(CHILD_REST), length_m=CHILD_HAND_M),
             Hand("right", still((0.44, 0.16, 0.12)), length_m=0.08), Hand("left", still((0.44, -0.16, 0.12)), length_m=0.08))
    truth = write_recording(tmp_path / "rec", hands, frames=round(2.4 * fps), fps=fps)
    spans = {0: ((0.9, 0.9 + 3.0 / fps),)}
    detections = {serial: detect_each(truth, serial, missing=spans, seed=n, pixel_noise=PIXEL_NOISE) for n, serial in enumerate(truth.cameras)}
    skeleton = build_skeleton(open_recording(truth.folder).cameras, detections, truth.rig())
    assert len(skeleton.hands) == 4
    assert_each_hand_is_one_hand(skeleton, truth, reported(skeleton, truth, spans, 1.5 / fps))


# The linking of hands over time, on hands reconstructed at each instant written out
# directly: this is what one camera's track of a hand looks like at 30 frames a second.


class Seen:
    """One hand as the reconstruction finds it at each instant of a timeline (NaN palm where it is not found).

    ``palm`` is where its palm center is, ``track`` which track of the camera's
    pictures it came from, ``label`` the detector's left/right label (0 for none).
    Each reconstruction is the synthetic hand's shape with that palm center, its
    joints placed by one camera and its depth to within ``error_mm``; or, where
    ``measured`` holds a span, by two cameras, which measured that span.
    """

    def __init__(self, time: np.ndarray, side: str = "right", length_m: float = ADULT_HAND_LENGTH_M, error_mm: float = 15.0):
        self.palm = np.full((len(time), 3), np.nan)
        self.track = np.zeros(len(time), int)
        self.label = np.zeros(len(time))
        self.measured = np.full(len(time), np.nan)
        self.shape = hand_shape(side, length_m)
        self.span = span_of(length_m)
        self.error_mm = error_mm

    def at(self, k: int) -> _Sighting:
        xyz = self.shape - self.shape[list(PALM)].mean(axis=0) + self.palm[k]
        two = bool(np.isfinite(self.measured[k]))
        return _Sighting(xyz, np.full(21, self.error_mm), np.full(21, TWO_VIEWS if two else ONE_VIEW, np.uint8), np.zeros(21, bool), {},
                         [self.label[k]], False, self.measured[k] if two else self.span, frozenset({(0, int(self.track[k]))}))


def linked(time: np.ndarray, hands: list[Seen]) -> Skeleton3D:
    """The hands followed through the timeline (``_hands_over_time``) from what each of ``hands`` holds."""
    found = [[hand.at(k) for hand in hands if np.isfinite(hand.palm[k]).all()] for k in range(len(time))]
    followed = [frozenset(source for hand in at for source in hand.sources) for at in found]
    return _hands_over_time(found, followed, time, [FRONT])


def palms(hand: Hand3D) -> np.ndarray:
    """(T, 3) Palm center of a hand found, NaN where none of its palm joints is known."""
    with np.errstate(invalid="ignore"):
        return np.nanmean(np.where((hand.state != MISSING)[..., None], hand.xyz, np.nan)[:, list(PALM)], axis=1)


def holders(skeleton: Skeleton3D, place: np.ndarray) -> np.ndarray:
    """(T,) The index of the hand found whose palm is within a centimeter of ``place`` (T, 3), -1 where none is."""
    near = np.array([hand.present & (np.linalg.norm(palms(hand) - place, axis=1) < 0.01) for hand in skeleton.hands])
    return np.where(near.any(axis=0), near.argmax(axis=0), -1)


def to_and_fro_palm(time: np.ndarray, start, step, period_s: float) -> np.ndarray:
    """(T, 3) Palm centers going from ``start`` to ``start + step`` and back once every ``period_s``."""
    return np.asarray(start, float) + np.outer(0.5 - 0.5 * np.cos(2.0 * np.pi * time / period_s), step)


def tracks_between(gone: np.ndarray) -> np.ndarray:
    """(T,) A camera's track number at each instant: a new track begins after each stretch of ``gone``."""
    return np.cumsum(np.r_[0, np.diff(gone.astype(int)) < 0])


def test_a_moment_of_the_working_hand_inside_its_gap_is_not_given_to_the_other_hand():
    # The working hand carries blocks to and fro, 30 cm in 0.6 s, and is lost twice on one
    # trip; in between it is found for a moment, alone, too briefly to stand against other
    # pieces. The other hand rested 30 cm away and was lost half a second earlier.
    time = np.arange(90) / 30.0
    working, resting = Seen(time), Seen(time, "left")
    working.palm[:] = to_and_fro_palm(time, (0.55, 0.15, 0.15), (0.0, -0.30, 0.0), 1.2)
    working.label[:] = 0.9
    gone = ((time > 0.78) & (time < 0.87)) | ((time > 0.91) & (time < 1.02))
    working.palm[gone], working.track[:] = np.nan, tracks_between(gone)
    resting.palm[time < 0.3] = (0.52, -0.25, 0.10)
    resting.label[:], resting.track[:] = -0.9, 100
    held = holders(linked(time, [working, resting]), working.palm)[~gone]
    # Every sample of the working hand, the moment included, is in one hand found.
    assert (held >= 0).all() and len(set(held)) == 1


def test_a_resting_hand_found_in_flickers_beside_a_moving_one_is_one_hand():
    # For 8 s the working hand goes to and fro and passes 8 cm from the other hand, which
    # rests and is found for 1, 2 or 3 instants at a time between misses of one or two.
    time = np.arange(240) / 30.0
    working, resting = Seen(time), Seen(time, "left")
    working.palm[:] = to_and_fro_palm(time, (0.55, -0.04, 0.12), (0.0, 0.25, 0.0), 1.2)
    working.label[:] = 0.9
    rng = np.random.default_rng(0)
    k, track = 0, 100
    while k < len(time):
        seen = slice(k, min(k + int(rng.integers(1, 4)), len(time)))
        resting.palm[seen] = (0.52, -0.12, 0.10) + rng.normal(0.0, 0.003, size=(seen.stop - seen.start, 3))
        resting.track[seen] = track
        k, track = seen.stop + int(rng.integers(1, 3)), track + 1
    resting.label[:] = -0.9
    assert len(linked(time, [working, resting]).hands) == 2


def test_a_place_a_camera_s_track_goes_over_to_as_it_begins_is_not_the_hand_s():
    # The other hand rests; the camera's track of it begins, at 1.0 s, with a
    # reconstruction 14 cm to the side (its picture of the working hand passing, with
    # the depth read beyond that), and then stays on it.
    time = np.arange(60) / 30.0
    working, resting = Seen(time), Seen(time, "left")
    working.palm[:] = to_and_fro_palm(time, (0.55, 0.20, 0.15), (0.0, -0.15, 0.0), 1.2)
    working.label[:] = 0.9
    resting.palm[time >= 1.0] = (0.52, -0.12, 0.10)
    first = int(np.argmax(time >= 1.0))
    resting.palm[first] = (0.52, 0.02, 0.10)
    resting.track[:], resting.label[:] = 100, -0.9
    assert holders(linked(time, [working, resting]), resting.palm)[first] == -1


def test_a_reading_that_puts_the_palm_on_something_else_does_not_move_the_hand():
    # Where the two models number the knuckles the other way around, each model alone is
    # a reading of the hand. Here the second model's keypoints lay on the pegboard and its
    # depth put that reading's palm 22 cm away; it is the reading whose numbering goes
    # with the hand's side, but the hand is where it was followed.
    time = np.arange(30) / 30.0
    hand = Seen(time, "left")
    hand.palm[:], hand.label[:] = (0.87, -0.04, -0.02), -0.9
    found = [[hand.at(k)] for k in range(len(time))]
    k = 15
    near, far = found[k][0], found[k][0]._replace(xyz=found[k][0].xyz + (-0.21, 0.03, 0.06))
    readings = tuple(_Reading(s.xyz, s.error_mm, s.state, s.occluded, {}) for s in (near, far))
    found[k] = [near._replace(handed=[0.0], readings=readings, named=(0.6, 0))]
    (left,) = _hands_over_time(found, [frozenset({(0, 0)})] * len(time), time, [FRONT]).hands
    assert np.linalg.norm(palms(left)[k] - hand.palm[k]) < 0.01


def test_two_hands_seen_at_once_more_than_a_span_apart_are_not_one_hand_handing_over():
    # The left hand rests until 1.0 s and is not seen again; at 1.0 s, while it is still
    # seen, a hand with no label is found 12 cm away and stays. The working hand goes to
    # and fro elsewhere, fast.
    time = np.arange(60) / 30.0
    working, resting, other = Seen(time), Seen(time, "left"), Seen(time, "left")
    working.palm[:] = to_and_fro_palm(time, (0.55, 0.40, 0.15), (0.0, -0.30, 0.0), 0.4)
    working.label[:], working.track[:] = 0.9, 200
    resting.palm[time <= 1.0] = (0.71, -0.04, 0.08)
    resting.label[:] = -0.9
    other.palm[time >= 1.0 - 0.5 / 30.0] = (0.65, 0.06, 0.08)
    other.track[:] = 100
    assert len(linked(time, [working, resting, other]).hands) == 3


def test_a_moment_the_detector_names_the_other_side_is_not_given_to_the_other_hand():
    # For 0.2 s, with a frame lost before it and two after, the detector calls the working
    # right hand left, as mediapipe does for up to a second at a time. The resting left
    # hand, 25 cm away, was lost half a second before and is found again later.
    time = np.arange(90) / 30.0
    working, resting = Seen(time), Seen(time, "left")
    working.palm[:] = to_and_fro_palm(time, (0.60, 0.20, 0.16), (0.0, -0.25, 0.0), 1.2)
    working.label[:] = 0.95
    working.label[(time > 1.48) & (time < 1.70)] = -0.6
    gone = ((time > 1.45) & (time < 1.48)) | ((time > 1.70) & (time < 1.75))
    working.palm[gone], working.track[:] = np.nan, tracks_between(gone)
    resting.palm[time < 1.0] = (0.80, -0.20, 0.05)
    resting.palm[time > 2.0] = (0.81, -0.19, 0.05)
    resting.label[:], resting.track[:] = -0.99, 100 + (time > 2.0)
    held = holders(linked(time, [working, resting]), working.palm)[~gone]
    assert len(set(held) - {-1}) == 1


def test_a_few_frames_of_another_hand_do_not_keep_a_hand_from_being_followed_across_a_fast_move():
    # The working hand moves 15 cm while lost for 0.1 s (1.1 m/s). The other hand, resting
    # 30 cm away, was found for 4 frames 0.8 s later, and not before or after: a piece of
    # a hand too short to show where that hand is.
    time = np.arange(90) / 30.0
    working, resting = Seen(time), Seen(time, "left")
    share = np.clip((time - 1.0) / 0.2, 0.0, 1.0)
    working.palm[:] = np.array([0.61, -0.12, 0.22]) + np.outer(0.5 - 0.5 * np.cos(np.pi * share), [0.0, 0.13, 0.07])
    working.label[:] = 0.95
    gone = (time > 1.05) & (time < 1.17)
    working.palm[gone], working.track[:] = np.nan, tracks_between(gone)
    resting.palm[(time > 1.95) & (time < 2.07)] = (0.72, -0.15, 0.07)
    resting.label[:], resting.track[:] = -0.9, 100
    held = holders(linked(time, [working, resting]), working.palm)[~gone]
    assert (held >= 0).all() and len(set(held)) == 1


def test_a_few_frames_of_something_else_soon_after_a_fast_move_do_not_split_the_hand():
    # The working hand carries blocks to and fro, 30 cm in 0.6 s, and is lost for 0.13 s
    # while it moves fastest. 0.2 s after it was lost, something 20 cm above where it was
    # lost (the other arm passing over, say) is found for three frames: as likely a place
    # for the hand by then as the one it is found again at, but seen too briefly to be
    # a hand of its own.
    time = np.arange(90) / 30.0
    working, other = Seen(time, "left"), Seen(time)
    working.palm[:] = to_and_fro_palm(time, (0.55, 0.15, 0.12), (0.0, -0.30, 0.0), 1.2)
    working.label[:] = -0.95
    gone = (time > 0.83) & (time < 0.97)
    first = np.flatnonzero(time > 0.83 + 0.2)[0]
    other.palm[first:first + 3] = working.palm[np.flatnonzero(gone)[0] - 1] + (0.0, 0.0, 0.20)
    other.track[:] = 100
    working.palm[gone], working.track[:] = np.nan, tracks_between(gone)
    held = holders(linked(time, [working, other]), working.palm)[~gone]
    assert (held >= 0).all() and len(set(held)) == 1


def test_a_hand_found_as_a_camera_loses_another_far_from_it_is_not_taken_for_it():
    # The working right hand is lost at 1.0 s and found again a second later. At the very
    # next instant the left hand, never seen before, is found 12 cm from where the right
    # one was lost, and stays: the camera's track of the one ends as its track of the
    # other begins, and nothing else is found that would distinguish the two.
    time = np.arange(90) / 30.0
    working, resting = Seen(time), Seen(time, "left")
    working.palm[:] = to_and_fro_palm(time, (0.55, 0.15, 0.12), (0.0, -0.20, 0.0), 2.4)
    working.label[:] = 0.9
    gone = (time > 1.0) & (time < 2.0)
    resting.palm[time > 1.0] = working.palm[np.flatnonzero(gone)[0] - 1] + (0.0, -0.12, -0.02)
    resting.label[:], resting.track[:] = -0.9, 100
    working.palm[gone], working.track[:] = np.nan, tracks_between(gone)
    skeleton = linked(time, [working, resting])
    held = [set(holders(skeleton, hand.palm)[np.isfinite(hand.palm).all(axis=1)]) for hand in (working, resting)]
    assert all(len(h) == 1 and -1 not in h for h in held) and held[0] != held[1]


def test_a_moment_found_long_after_a_hand_was_lost_and_far_from_it_is_not_given_to_it():
    # The hand is lost at 1.0 s for good. A second later something is found for two
    # instants, 25 cm from where the hand was lost: within reach of a hand in that time,
    # but too short to say it was one, and with nothing after it that it would lead to.
    time = np.arange(90) / 30.0
    hand, moment = Seen(time), Seen(time)
    hand.palm[:] = to_and_fro_palm(time, (0.55, 0.10, 0.12), (0.0, -0.15, 0.0), 2.4)
    hand.label[:] = 0.9
    lost = hand.palm[np.flatnonzero(time <= 1.0)[-1]].copy()
    hand.palm[time > 1.0] = np.nan
    k = np.flatnonzero(time >= 2.0)[0]
    moment.palm[k:k + 2] = lost + (0.0, 0.25, 0.0)
    moment.track[:] = 100
    assert holders(linked(time, [hand, moment]), moment.palm)[k] == -1


@pytest.mark.parametrize("length_m", [ADULT_HAND_LENGTH_M, CHILD_HAND_M], ids=["adult", "4-year-old"])
@pytest.mark.parametrize("instants", [1, 2])
def test_the_path_of_a_hand_is_not_drawn_to_a_moment_found_off_its_way(length_m, instants):
    # The hand moves slowly; at 60 frames a second it is lost at 1.0 s for 0.13 s and
    # found again near where it was lost. Three instants after it was lost, something is
    # found for one or two instants 15 cm to its side: as soon as a fast move of the hand
    # would be found, but off its way. It stays with the hand, which may have moved that
    # fast, but the hand's path is drawn neither to it nor from it.
    time = np.arange(180) / 60.0
    hand, moment = Seen(time, length_m=length_m), Seen(time, length_m=length_m)
    hand.palm[:] = to_and_fro_palm(time, (0.55, 0.10, 0.10), (0.0, -0.10, 0.0), 2.0)
    hand.label[:] = 0.9
    gone = (time > 1.01) & (time < 1.13)
    k = np.flatnonzero(gone)[3]
    moment.palm[k:k + instants] = hand.palm[k] + (0.0, 0.15, 0.0)
    moment.track[:] = 100
    hand.palm[gone], hand.track[:] = np.nan, tracks_between(gone)
    skeleton = linked(time, [hand, moment])
    (followed,) = set(holders(skeleton, hand.palm)[np.isfinite(hand.palm).all(axis=1)])
    assert holders(skeleton, moment.palm)[k] == followed
    assert not skeleton.hands[followed].present[gone & ~np.isfinite(moment.palm).all(axis=1)].any()


@pytest.mark.parametrize("length_m", [ADULT_HAND_LENGTH_M, CHILD_HAND_M], ids=["adult", "4-year-old"])
def test_the_path_of_a_hand_that_moves_fast_is_drawn_through_a_moment_found_on_its_way(length_m):
    # The working hand carries blocks to and fro, 30 cm in 0.3 s, and is lost for 0.1 s
    # twice as it moves fastest, with a moment found in between: each time it is found
    # farther from where it was than its span, but the moment lies on its way. The path
    # is drawn across both gaps, through the moment, where the hand went.
    time = np.arange(90) / 30.0
    hand = Seen(time, length_m=length_m)
    went = to_and_fro_palm(time, (0.55, 0.15, 0.12), (0.0, -0.30, 0.0), 0.6)
    hand.palm[:] = went
    hand.label[:] = 0.9
    gone = ((time > 0.36) & (time < 0.44)) | ((time > 0.47) & (time < 0.56))
    hand.palm[gone], hand.track[:] = np.nan, tracks_between(gone)
    skeleton = linked(time, [hand])
    (followed,) = set(holders(skeleton, hand.palm)[np.isfinite(hand.palm).all(axis=1)])
    drawn = skeleton.hands[followed]
    assert drawn.present[gone].all()
    assert np.linalg.norm(palms(drawn)[gone] - went[gone], axis=1).max() < 0.03


@pytest.mark.parametrize("length_m", [ADULT_HAND_LENGTH_M, CHILD_HAND_M], ids=["adult", "4-year-old"])
def test_the_path_is_drawn_through_a_moment_off_the_hand_s_way_where_its_place_fits_the_hand(length_m):
    # The working hand carries blocks over the partition, 30 cm in 0.6 s, its path arcing
    # 20 cm up. It is lost for three frames on either side of the top of the arc, where
    # it is found for a moment 9 cm above the straight way between where it was lost and
    # where it was found again. The other hand rests 30 to 60 cm away, so the hands were
    # seen in a large space, and a hand moving the way this one does is likelier at the
    # moment's place than anything found anywhere in that space: the path is drawn
    # through it.
    time = np.arange(90) / 30.0
    share = 0.5 - 0.5 * np.cos(2.0 * np.pi * time / 1.2)
    went = np.stack([np.full(len(time), 0.55), 0.15 - 0.30 * share, 0.12 + 0.20 * np.sin(np.pi * share)], axis=1)
    hand, resting = Seen(time, length_m=length_m), Seen(time, "left", length_m=length_m)
    hand.palm[:] = went
    hand.label[:] = 0.9
    resting.palm[:] = (0.30, -0.45, 0.0)
    resting.label[:], resting.track[:] = -0.9, 100
    top = np.flatnonzero(time >= 1.5)[0]
    gone = (np.abs(time - time[top]) < 0.13) & (np.arange(len(time)) != top)
    hand.palm[gone], hand.track[:] = np.nan, tracks_between(gone)
    skeleton = linked(time, [hand, resting])
    (followed,) = set(holders(skeleton, hand.palm)[np.isfinite(hand.palm).all(axis=1)])
    drawn = skeleton.hands[followed]
    assert drawn.present[gone].all()
    assert np.linalg.norm(palms(drawn)[gone] - went[gone], axis=1).max() < 0.03


@pytest.mark.parametrize("off", [1, 0], ids=["ends off the way", "begins off the way"])
def test_the_path_of_a_hand_is_not_drawn_to_a_moment_part_of_which_lies_off_its_way(off):
    # The hand rests, followed in two pieces with two instants missing on either side of a
    # piece of two instants, at 30 frames a second. One of the two is where the hand is,
    # the other 15 cm above it (its depth read on the other forearm passing over it, say).
    # The piece is put into the gap, being found as soon as a fast move of the hand would
    # be, but the path is drawn neither to it nor from it.
    time = np.arange(90) / 30.0
    hand = Seen(time)
    hand.palm[:] = (0.55, 0.0, 0.08)
    hand.palm[31 + off] += (0.0, 0.0, 0.15)

    def piece(instants) -> dict:
        track = _new_track(len(time))
        for k in instants:
            _store(track, k, hand.at(k))
        return track

    # The space a recording's hands are seen in: 50 by 40 by 30 cm.
    (track,) = _join_fragments([piece(range(0, 30)), piece((31, 32)), piece(range(34, 90))], time, hand.span, 0.06)
    found = _finish_track(track, time)
    assert found.present[[31, 32]].all() and not found.present[[30, 33]].any()


def test_a_child_s_hand_found_beside_its_other_hand_as_that_one_leaves_is_not_taken_for_it():
    # Two cameras at 60 frames a second. A 4-year-old's hand rests until 1.0 s and is then
    # gone; its other hand comes into view 5 cm from it at 0.95 s, so that the two are
    # seen at once for a moment, farther apart than the child's span. Both lie flat and
    # no detector names their sides. A therapist's two hands rest in view throughout, so
    # that the recording's span is an adult's, within which the child's two hands lie.
    time = np.arange(180) / 60.0
    leaving, coming = Seen(time, length_m=CHILD_HAND_M), Seen(time, "left", length_m=CHILD_HAND_M)
    leaving.shape, coming.shape = hand_shape("right", CHILD_HAND_M, bend=0.0), hand_shape("left", CHILD_HAND_M, bend=0.0)
    leaving.palm[time <= 1.0] = (0.55, 0.0, 0.08)
    coming.palm[time >= 0.95] = (0.55, -0.05, 0.08)
    coming.track[:] = 100
    therapist = [Seen(time, side, length_m=0.08) for side in ("right", "left")]
    for n, hand in enumerate(therapist):
        hand.palm[:] = (0.44, 0.16 - 0.32 * n, 0.12)
        hand.label[:], hand.track[:] = 0.9 - 1.8 * n, 200 + n
    for hand in (leaving, coming, *therapist):
        hand.measured[:] = hand.span
    skeleton = linked(time, [leaving, coming, *therapist])
    held = [set(holders(skeleton, hand.palm)[np.isfinite(hand.palm).all(axis=1)]) for hand in (leaving, coming)]
    assert all(len(h) == 1 and -1 not in h for h in held) and held[0] != held[1]


@pytest.mark.parametrize("measurements, ratio", [(10, 1.58), (SIZE_SAMPLES, 1.32)])
def test_a_hand_measured_as_unevenly_as_the_demo_hand_stays_one_hand(measurements, ratio):
    # Two cameras at 60 frames a second measure a hand's size until it is lost for 0.1 s,
    # and at 10 or 30 instants after it is found again. The medians before and after
    # differ almost as much as the size limits allow: the medians of two runs of that
    # many measurements of the adult's hand in the demo recordings differed by up to 1.44
    # (10) and 1.21 (30), and its size by 9.7% between two of its recordings. Nothing
    # else is in view: it is one hand.
    time = np.arange(180) / 60.0
    hand = Seen(time)
    hand.palm[:] = to_and_fro_palm(time, (0.55, 0.10, 0.12), (0.0, -0.15, 0.0), 2.4)
    hand.label[:] = 0.9
    gone = (time > 1.5) & (time < 1.6)
    hand.measured[time < 1.5] = hand.span
    hand.measured[np.flatnonzero(time > 1.6)[:measurements]] = ratio * hand.span
    hand.palm[gone], hand.track[:] = np.nan, tracks_between(gone)
    (found,) = linked(time, [hand]).hands
    assert found.present[~gone].all()


# ---------------------------------------------------------------------------
# The parts
# ---------------------------------------------------------------------------


def evidence(hand: Hand3D) -> dict:
    """What decided the hand's side, without the count of label votes behind it."""
    return {key: hand.side_evidence[key] for key in ("shape", "detector_label", "agree")}


def turned(shape: np.ndarray, seed: int) -> np.ndarray:
    """The same hand somewhere else, facing some other way."""
    rng = np.random.default_rng(seed)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    return shape @ q.T + rng.normal(size=3)


@pytest.mark.parametrize("length_m", [0.07, 0.045])
@pytest.mark.parametrize("bend", [1.0, 0.25])
def test_chirality_tells_a_right_hand_from_its_mirror_image_however_it_is_held(bend, length_m):
    right = hand_shape("right", length_m, bend)
    left = hand_shape("left", length_m, bend)
    assert left == pytest.approx(right * [1.0, -1.0, 1.0])
    for seed in range(5):
        assert chirality(turned(right, seed)[None]) == pytest.approx(1.0)
        assert chirality(turned(left, seed)[None]) == pytest.approx(-1.0)


def test_chirality_has_no_opinion_without_a_hand():
    assert chirality(np.full((4, 21, 3), np.nan)) == 0.0
    assert chirality(np.empty((0, 21, 3))) == 0.0


def test_chirality_has_no_opinion_on_a_hand_that_is_always_flat():
    flat = turned(hand_shape("right", bend=0.0), 0)
    assert abs(chirality(np.stack([flat] * 30))) < 0.3


def test_chirality_goes_by_the_frames_in_which_the_fingers_are_bent():
    flat, bent = hand_shape("left", bend=0.02), hand_shape("left", bend=1.0)
    frames = np.stack([flat] * 30 + [bent] * 3 + [np.full((21, 3), np.nan)] * 5)
    assert chirality(frames) == pytest.approx(-1.0)
    # A few frames with the wrong shape (fingers of a right hand) do not outvote many clear ones.
    mixed = np.stack([hand_shape("left")] * 20 + [hand_shape("right")] * 5)
    assert chirality(mixed) == pytest.approx(-0.6)


def test_shape_alone_cannot_tell_backward_bent_fingers_from_the_other_hand():
    # A right hand with its fingers bent backward is the mirror image of a left
    # hand with its fingers bent forward; no measure of shape can separate them.
    assert chirality(hand_shape("right", bend=-0.5)[None]) == pytest.approx(-1.0)


@pytest.mark.parametrize("shape, label, side, agree", [
    (1.0, 0.9, "right", True),
    (-0.8, -0.6, "left", True),
    (0.0, 0.9, "right", None),      # a hand that stayed flat: the detector's label decides
    (-1.0, 0.0, "left", None),      # a hand the labeling model never saw: the shape decides
    (-1.0, 0.9, "unknown", False),  # contradiction, as with backward-bent fingers: ask the clinician
    (0.1, -0.2, "unknown", None),   # neither is clear
])
def test_side_needs_shape_and_label_not_to_contradict_each_other(shape, label, side, agree):
    decided, evidence = decide_side(shape, label)
    assert decided == side and evidence["agree"] is agree


@pytest.mark.parametrize("elapsed_s, error_m, speed", [(0.05, 0.01, 0.3), (1.0, 0.02, 0.1), (5.0, 0.005, 0.6)])
def test_the_likelihood_of_finding_a_hand_again_is_a_density_in_space(elapsed_s, error_m, speed):
    # A place for a hand found again is weighed against the place of something that is no
    # hand, a density spread evenly over the space the hands were seen in, so its
    # likelihood has to be a density too: over all places, it adds up to one.
    total, _ = quad(lambda d: 4.0 * np.pi * d * d * np.exp(_likelihood(d, elapsed_s, error_m, speed)), 0.0, np.inf)
    assert total == pytest.approx(1.0, rel=1e-6)


def test_a_hand_is_present_with_its_wrist_or_three_palm_joints():
    state = np.full((4, 21), MISSING, dtype=np.uint8)
    state[0, 0] = ONE_VIEW  # the wrist alone
    state[1, [5, 9, 13]] = TWO_VIEWS  # three knuckles
    state[2, [5, 9]] = TWO_VIEWS  # two knuckles and all the fingertips are not enough
    state[2, [4, 8, 12, 16, 20]] = TWO_VIEWS
    hand = Hand3D("right", {}, np.zeros((4, 21, 3)), np.zeros((4, 21)), state, np.zeros((4, 21), bool))
    assert hand.present.tolist() == [True, True, False, False]


def test_a_skeleton_survives_saving_and_loading(tmp_path, clean):
    clean.save(tmp_path / "skeleton.npz")
    loaded = Skeleton3D.load(tmp_path / "skeleton.npz")
    assert np.array_equal(loaded.time, clean.time)
    assert loaded.cameras_used == clean.cameras_used and loaded.rejected_s == clean.rejected_s
    assert loaded.hand_size_m == clean.hand_size_m and loaded.hand_size_from == clean.hand_size_from
    (hand,), (original,) = loaded.hands, clean.hands
    assert hand.side == original.side and hand.side_evidence == original.side_evidence
    assert hand.size_m == original.size_m and hand.size_samples == original.size_samples
    assert np.array_equal(hand.state, original.state) and np.array_equal(hand.occluded, original.occluded)
    # Positions are stored in single precision: a tenth of a micrometer at this range.
    assert np.allclose(hand.xyz, original.xyz, atol=1e-6, equal_nan=True)
    assert np.allclose(hand.error_mm, original.error_mm, atol=1e-4, equal_nan=True)
    assert [p.name for p in tmp_path.glob("skeleton*")] == ["skeleton.npz"]
