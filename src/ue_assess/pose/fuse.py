"""Combine the cameras' 2D hand detections into 3D hand trajectories.

For every instant of the recording this module answers three questions: which hands
are on the table, where each of their 21 joints is in the world (table) frame, and how
far that position can be trusted.

The position of a joint comes from measurement, never from an assumed hand shape:

* seen by two cameras: the point where the two viewing rays pass closest;
* seen by one camera: the point on that camera's ray at the depth its depth sensor
  measured there;
* otherwise: missing. Gaps of a few frames are bridged by interpolation and marked as
  such; longer gaps stay gaps.

Each joint position has an error estimate in millimeters, built from observed
quantities: how far the two rays miss each other, how far the two keypoint models
disagree, and how much pixel noise matters at that range and viewing geometry. The app
colors overlays and flags measures from this number.

Distances that decide which detections are one hand are measured in units of the
hand's own size, its span: the largest distance between two of its palm joints (the
wrist and the four knuckles). However the hand is turned, some pair of palm joints
lies across the line of sight, so the span stays usable when the fingers point at a
camera, and it scales with the hand.

Hands are identified only where the evidence is clear. A hand found at one instant is
taken to be the one found at the previous instant only if all of these hold: a hand of
its size could have moved between the two places in that time, no other detection is
about as near, and no camera tracked the two as different hands in its images. One
hand found twice is kept once.

Where a hand was lost, or a camera may have switched from one hand to another, the
pieces before and after are joined afterwards, all at once, and only where it is clear
which hand they belong to. A left hand is never joined with a right hand, nor two
hands of plainly different sizes, nor any pair for which another answer is about as
likely. A piece that could belong to either hand is left unjoined, so that a track
does not switch from one hand to the other. A piece seen only for a moment may be the
hand, a detector's false flash, or another hand found briefly. It is assigned where it
plainly belongs, if anywhere, once the longer pieces are joined.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

import numpy as np
from scipy.integrate import quad
from scipy.optimize import linear_sum_assignment

from ue_assess.geometry.calibrate import RigCalibration, interpolate_to
from ue_assess.geometry.plane import depth_noise_m
from ue_assess.geometry.triangulate import closest_point_to_rays, position_sd
from ue_assess.io.recording import Camera, RecordingError
from ue_assess.numeric import missing_is_fine
from ue_assess.pose.extract import Detections2D
from ue_assess.pose.hand_models import KNUCKLES, PALM, WRIST

# How a joint position was obtained.
MISSING, TWO_VIEWS, ONE_VIEW, INTERPOLATED = 0, 1, 2, 3

# Two detections in one image are the same hand when their palm centers are closer
# than this fraction of the hand's span in that image (see _span_px). The palm is
# used because the two models often place the fingers of a fast-moving or
# half-hidden hand differently. Its center is used because one model sometimes
# numbers the knuckles in the opposite order from the other, which does not move the
# center. The limit lies between two cases: two detections of one hand put its palm
# center at nearly the same place, while two hands lying side by side have their
# palm centers most of a span apart (see ONE_HAND_SPANS).
SAME_HAND = 0.6
# How far apart, as a fraction of the hand's span, the two models can put the palm
# center of one hand. A detection that is nearer to one hand than to another by less
# than this could be either of them.
SAME_HAND_SCATTER = 0.2
# How far apart, as a fraction of the hand's span, the two models can put the same
# joint of a hand where they number the knuckles alike. Two positions of a joint
# that differ by more than this are not taken to agree.
SAME_JOINT = 0.3
# Hands in two cameras are the same hand when their rays miss by less than this many
# of the hand's spans across the line of sight (median over joints; see _pair_gap).
# The hands the two cameras saw at the same instants of the demo recordings missed
# by 0.05 of that span (4 mm) in the median, by less than 0.10 in 90% and 0.18 in
# 99% of 5,726 pairs (the span: 7.7 cm in the median). Two different hands lying
# side by side miss by more: in the geometry of the demo rig, rays to two hands whose
# palm centers lay 1.0 to 1.6 of their span apart missed by 0.58 of that distance,
# which is 2.9 cm for two 4-year-old's hands 5 cm apart.
MATCH_GAP_SPANS = 0.35
# A camera's two models sometimes number the knuckles of a hand in opposite orders
# (_turned). The other camera then decides which model to use, if one model's rays
# meet the other camera's rays by this much better than the other model's do. The
# margin is more than the spread of true matches above (7.8 mm for 90% of them). The
# demo recordings show a right hand throughout. In 202 of the 226 such disagreements
# there, mediapipe called it a left hand, so rtmpose was right. Where the two models'
# rays met the other camera's 1 cm or more apart, the better-meeting model was
# rtmpose in all 36 cases; where they met less than 1 cm apart, in 117 of 166.
RAYS_DECIDE_M = 0.01
# Two reconstructions at one instant whose palm centers are closer than this many
# hand spans are one hand found twice. Two different hands that close would overlap:
# the knuckle row alone measures 0.78 of the span (median over the two-camera
# reconstructions of the demo recordings; 0.64 for the narrowest 5%). For the adult of
# the demo recordings this is 6 cm. A small child's hands side by side are closer
# than 6 cm and are still two hands, which is why the limit is in spans.
ONE_HAND_SPANS = 0.75
# Assumed 3D distance between the two keypoint models' positions for the same joint.
# Used as the model-uncertainty term when only one model saw a joint and their
# disagreement cannot be measured directly.
TYPICAL_MODEL_SPREAD_M = 0.006
# Keypoint localization noise assumed when turning pixels into millimeters.
PIXEL_SD = 1.5
# Something this much nearer to the camera than the joint is treated as hiding it.
OCCLUDER_MARGIN_M = 0.03
# Gaps no longer than this are bridged by interpolation. A hand moving at 1 m/s
# covers 15 cm in that time, so bridging anything longer would invent a trajectory.
# A piece of track found within this time of another lies where that hand would
# otherwise be interpolated (see _place_short).
MAX_BRIDGE_S = 0.15
# No hand moves faster than its own span in a sixtieth of a second: 4.4 to 4.8 m/s for
# the adult of the demo recordings, whose span measured 7.4 to 7.9 cm (Skeleton3D.
# hand_size_m of each recording). The fastest that adult's palm moved, in the Box and
# Blocks Test, was 2.7 m/s (34 spans per second; below 1.9 m/s 99.9% of the time).
# Used only to refuse linking two sightings that no hand could have connected in the
# time between them. It is a physical bound, not a typical value. It scales with the
# hands measured in the recording, so a child's smaller hands are allowed the same
# number of their own spans.
HAND_SPANS_PER_S = 60.0
# A joint is off by more than three times its stated error in under 1% of cases;
# tests/test_fuse.py holds the error estimate to that standard. Two sightings of one
# place are therefore assumed to lie within this many times their combined stated
# error of each other. A detected hand is matched to a tracked hand only if it is
# nearer to it than to any other by more than that.
ERROR_BOUND = 3.0
# A hand tracked in one camera for less than this, from its first frame to its last,
# is detector noise. Take the hands tracked in one camera for under 8 frames in the
# demo recordings. The 17 that the other camera never saw, although it had a clear
# view of the spot, appeared in one or two consecutive frames (16.8 ms apart), so
# each lasted less than three frame periods (50 ms). Of the 11 seen in 3 to 6
# frames, all but one were seen by the other camera too. A track that is kept spans
# more than any such flash at either frame rate: four frames at 60 a second (50 ms)
# or three at 30 (67 ms). The value is below 50 ms by more than the jitter of frame
# times (1 to 2 ms). A real hand's track that lasts only a moment between detector
# misses is dropped as well; the resulting gaps in the hand's 3D track are bridged.
NOISE_S = 0.045
# Two pieces of track belong to plainly different hands when their median spans
# differ by more than two pieces of one hand can. Each span is measured at instants
# at which two cameras saw all five palm joints. SIZE_RATIOS holds the largest ratio
# allowed for the number of such instants in the piece that has fewer (interpolated
# between the listed numbers; the last ratio applies beyond the last number).
#
# The ratios come from one adult's right hand, the only hand two cameras have
# measured: the three demo recordings. In each, the hand's measurements were taken
# in time order, N consecutive ones at a time, as a piece of track holds them, and
# the medians of every two such runs that share no measurement were compared. The
# largest ratio was 1.44 for N = 10, 1.32 for 15, 1.24 for 20 and 1.21 for 30, each
# in the Box and Blocks Test (1.21, 1.20, 1.19 and 1.14 in the Nine-Hole Peg Test,
# 1.25, 1.16, 1.11 and 1.09 in the Functional Dexterity Test). The activity changes
# a hand's measured span: the same hand's median span over a whole recording was
# 8.08 cm in the Box and Blocks Test and 7.36 cm in the Functional Dexterity Test,
# 9.7% apart. Each ratio is allowed that much more, rounded up to two decimals.
#
# Fewer than 10 instants decide nothing: over 5 the largest ratio was already 1.65,
# and 1.81 with the margin, as far apart as a 4-year-old's hand and an adult's. If
# span scales with the length of the hand, a 4-year-old's hand, 10 cm from wrist to
# middle fingertip, has 0.55 of the span of an adult's 18 cm hand (a ratio of 1.8).
# The two are then distinguished from 10 instants on, a sixth of a second at 60
# frames a second. A 14 cm hand (1.29) is never distinguished from an 18 cm one.
#
# One camera's depth makes the span too uncertain for this: a depth read beside a
# palm joint, on the table or on an object, moves that joint along the line of sight
# and changes the span with it. So only spans measured by two cameras count.
# ue_assess.tasks treats two hands as two people's when each was measured at
# SIZE_SAMPLES instants or more and their sizes differ by more than SIZE_RATIO.
SIZE_SAMPLES = 30
SIZE_RATIO = 1.33
SIZE_RATIOS = ((10, 1.59), (15, 1.46), (20, 1.37), (SIZE_SAMPLES, SIZE_RATIO))
# One assignment of a piece of track to a hand is clearly more likely than another
# when it is at least this many times as likely: "strong" evidence on Jeffreys'
# scale of likelihood ratios.
PLAIN_RATIO = 10.0


@dataclass
class Hand3D:
    """One physical hand followed through the recording."""

    side: str  # "left", "right" or "unknown"
    side_evidence: dict  # how the side was decided, for display
    xyz: np.ndarray  # (T, 21, 3) world frame, meters, NaN where missing
    error_mm: np.ndarray  # (T, 21) estimated position error
    state: np.ndarray  # (T, 21) one of MISSING, TWO_VIEWS, ONE_VIEW, INTERPOLATED
    occluded: np.ndarray  # (T, 21) True where a camera's view of the joint was blocked
    # The hand's span (the largest distance between two of its palm joints), meters:
    # the median over the instants at which two cameras saw all five palm joints, and
    # how many such instants there were. NaN where there were none, as with one camera.
    size_m: float = np.nan
    size_samples: int = 0

    @property
    def present(self) -> np.ndarray:
        """(T,) True where at least the wrist or three palm joints are known."""
        known = self.state != MISSING
        return known[:, WRIST] | (known[:, list(PALM)].sum(axis=1) >= 3)


@dataclass
class Skeleton3D:
    """All hands of a recording on one regular timeline."""

    time: np.ndarray  # (T,) seconds on the recording timeline
    hands: list[Hand3D] = field(default_factory=list)
    cameras_used: list[str] = field(default_factory=list)
    # Seconds of "hand" detections that were dropped as false: seen briefly by one
    # camera at a spot the other camera had a clear view of and saw no hand.
    rejected_s: float = 0.0
    # The size of the hands in this recording, meters: the median, over every hand
    # reconstructed at every instant, of its span (the largest distance between two
    # of its palm joints; see _span_m). NaN where no hand was reconstructed. Use it to
    # scale distances to the patient's hands; where another person's hands are in view
    # it lies between theirs and the patient's, and Hand3D.size_m is each hand's own.
    hand_size_m: float = np.nan
    # What the size is based on: how many reconstructions, the share of them seen by
    # two cameras, and the middle half of their spans (meters).
    hand_size_from: dict = field(default_factory=dict)
    # Per camera serial, how many of the depth images the reconstruction needed could
    # not be read. Each is treated as an instant without depth. Cameras with none are
    # left out.
    unreadable_depth: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        arrays = {"time": self.time, "n_hands": np.array(len(self.hands)), "cameras_used": np.array(self.cameras_used),
                  "rejected_s": np.array(self.rejected_s), "hand_size_m": np.array(self.hand_size_m),
                  "hand_size_from": np.array(repr(self.hand_size_from)), "unreadable_depth": np.array(repr(self.unreadable_depth))}
        for i, hand in enumerate(self.hands):
            arrays[f"h{i}_xyz"] = hand.xyz.astype(np.float32)
            arrays[f"h{i}_error_mm"] = hand.error_mm.astype(np.float32)
            arrays[f"h{i}_state"] = hand.state.astype(np.uint8)
            arrays[f"h{i}_occluded"] = hand.occluded
            arrays[f"h{i}_side"] = np.array(hand.side)
            arrays[f"h{i}_side_evidence"] = np.array(repr(hand.side_evidence))
            arrays[f"h{i}_size"] = np.array([hand.size_m, hand.size_samples])
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> "Skeleton3D":
        import ast

        with np.load(path) as z:
            hands = [
                Hand3D(
                    side=str(z[f"h{i}_side"]),
                    side_evidence=ast.literal_eval(str(z[f"h{i}_side_evidence"])),
                    xyz=z[f"h{i}_xyz"].astype(float),
                    error_mm=z[f"h{i}_error_mm"].astype(float),
                    state=z[f"h{i}_state"],
                    occluded=z[f"h{i}_occluded"],
                    # A saved skeleton may have no per-hand sizes; the defaults then apply.
                    **({"size_m": float(z[f"h{i}_size"][0]), "size_samples": int(z[f"h{i}_size"][1])} if f"h{i}_size" in z else {}),
                )
                for i in range(int(z["n_hands"]))
            ]
            # A saved skeleton may have no hand size.
            size = float(z["hand_size_m"]) if "hand_size_m" in z else np.nan
            size_from = ast.literal_eval(str(z["hand_size_from"])) if "hand_size_from" in z else {}
            # A saved skeleton may have no count of unreadable depth images.
            unreadable = ast.literal_eval(str(z["unreadable_depth"])) if "unreadable_depth" in z else {}
            return cls(time=z["time"], hands=hands, cameras_used=[str(s) for s in z["cameras_used"]],
                       rejected_s=float(z["rejected_s"]), hand_size_m=size, hand_size_from=size_from, unreadable_depth=unreadable)


# ---------------------------------------------------------------------------
# Step 1: per camera, group detections into hands and follow them over frames
# ---------------------------------------------------------------------------


@dataclass
class _Track2D:
    """One hand followed through consecutive frames of one camera."""

    frames: list[int] = field(default_factory=list)
    keypoints: list[np.ndarray] = field(default_factory=list)  # each (models, 21, 2), NaN where a model has no answer
    labels: list[tuple[float, int]] = field(default_factory=list)  # each (left/right label, the model that gave it); see _hands_in_frame


def _span_px(kp: np.ndarray) -> float:
    """Span of a hand in the image, pixels: the largest distance between two of its palm joints.

    ``kp`` is one detection (21, 2) or the per-model keypoints of one hand (models,
    21, 2), whose spans are averaged. The wrist-to-middle-knuckle distance alone
    shrinks to a few pixels when the fingers point at the camera. Among the five palm
    joints, some pair stays apart by at least the width of the knuckle row (about 0.7
    of the span) however the hand is turned. Each model is measured on its own,
    because averaging two detections that number the knuckles in opposite orders
    puts both side knuckles in the middle.
    """
    spans = []
    for one in kp.reshape(-1, 21, 2):
        palm = one[list(PALM)]
        palm = palm[np.isfinite(palm).all(axis=1)]
        if len(palm) >= 2:
            spans.append(float(np.linalg.norm(palm[:, None] - palm[None], axis=-1).max()))
    return float(np.mean(spans)) if spans else np.nan


def _palm_center_px(kp: np.ndarray) -> np.ndarray:
    """Center (2,) of the palm joints of one detection (21, 2) or of per-model keypoints (models, 21, 2)."""
    with missing_is_fine():
        return np.nanmean(kp.reshape(-1, 21, 2)[:, list(PALM)].reshape(-1, 2), axis=0)


def _knuckle_line(kp: np.ndarray) -> np.ndarray:
    """Little-finger knuckle to index knuckle (2,) of one detection (21, 2), or of the mean of per-model keypoints (models, 21, 2)."""
    with missing_is_fine():
        mean = np.nanmean(kp.reshape(-1, 21, 2), axis=0)
    return mean[5] - mean[17]


def _order(line_a: np.ndarray, line_b: np.ndarray, span: float) -> int:
    """Whether two sightings of one hand have its knuckles in the same order (1), in opposite orders (-1), or undecided (0).

    ``line_a`` and ``line_b`` run from the little-finger knuckle to the index knuckle
    (``_knuckle_line``), and ``span`` is the hand's span, in the same units. The
    position of the lines does not matter, so a sighting can be compared with one
    from the previous instant. A knuckle is located to within SAME_JOINT spans (where
    two models agree about a hand). So two lines clearly point the same way or
    opposite ways only if the magnitude of their dot product exceeds that fraction
    of a span, squared. Shorter lines come from a hand seen edge on, with its
    knuckles nearly on top of each other in the picture. 0 where either line is
    missing.
    """
    product = float(np.dot(line_a, line_b))
    clear = (SAME_JOINT * span) ** 2
    return 1 if product > clear else -1 if product < -clear else 0


def _keeps_order(lines: list[np.ndarray], reference: np.ndarray | None, span: float) -> int | None:
    """Which of two readings of a hand, mirror images of each other, keeps the order of the reference line (``_order``).

    ``lines`` are the readings' knuckle lines. A line that keeps the reference's
    order selects its own reading; a line that reverses it selects the other
    reading. None if neither line decides, or if the two select different readings.
    """
    if reference is None:
        return None
    votes = {m if found > 0 else 1 - m for m, line in enumerate(lines) for found in [_order(line, reference, span)] if found}
    return votes.pop() if len(votes) == 1 else None


def _hands_in_frame(det: Detections2D, k: int) -> list[tuple[np.ndarray, tuple[float, int]]]:
    """Group the detections of frame ``k`` from all models into distinct hands.

    Returns one ``(keypoints, label)`` pair per hand, where ``keypoints`` is (models,
    21, 2) with NaN rows for a model that did not find this hand, and ``label`` is the
    detector's left/right label (positive for right) and the index of the model that
    gave it, (0.0, -1) where none did.

    Two boxes of one model around the same hand count once, and the first is kept.
    Each model's detections are then matched to the hands found by the models before
    it, by the distance between palm centers:

    * a detection joins the hand it is plainly nearest to (``_plain_matches``);
    * a detection within reach of a hand that is not plainly matched to one (two
      hands could equally take it, or its hand took another detection) is not used;
    * a detection within reach of no hand becomes a new hand.
    """
    keypoints: list[np.ndarray] = []
    labels: list[tuple[float, int]] = []
    for m, model in enumerate(det.models):
        found: list[tuple[np.ndarray, float]] = []
        for slot in np.nonzero(np.isfinite(det.keypoints[model][k]).all(axis=(1, 2)))[0]:
            kp = det.keypoints[model][k, slot].astype(float)
            if not any(np.linalg.norm(_palm_center_px(kp) - _palm_center_px(other)) < SAME_HAND * max(_span_px(kp), _span_px(other))
                       for other, _ in found):
                found.append((kp, float(det.handedness[model][k, slot])))
        distance = np.full((len(keypoints), len(found)), np.inf)
        margin = np.zeros_like(distance)
        for h, existing in enumerate(keypoints):
            for n, (kp, _) in enumerate(found):
                size = max(_span_px(existing), _span_px(kp))
                apart = np.linalg.norm(_palm_center_px(existing) - _palm_center_px(kp))
                if apart < SAME_HAND * size:
                    distance[h, n], margin[h, n] = apart, SAME_HAND_SCATTER * size
        pairs = _plain_matches(distance, margin)
        for h, n in pairs:
            keypoints[h][m] = found[n][0]
            if found[n][1] and not labels[h][0]:
                labels[h] = (found[n][1], m)
        for n in sorted(set(range(len(found))) - {n for _, n in pairs}):
            if np.isinf(distance[:, n]).all():
                keypoints.append(np.full((len(det.models), 21, 2), np.nan))
                keypoints[-1][m] = found[n][0]
                labels.append((found[n][1], m) if found[n][1] else (0.0, -1))
    return list(zip(keypoints, labels))


def _plain_matches(distance: np.ndarray, margin: np.ndarray) -> list[tuple[int, int]]:
    """Pair the hands followed so far (rows) with the hands found now (columns) where the pairing is plain.

    ``distance`` is infinite where a followed hand could not have reached a hand
    found now. Pairs are considered nearest first. A pair is made only if every other
    unpaired candidate of either hand is farther by more than ``margin``, which is
    what the uncertainty of the positions can account for. A hand found now that
    could equally be either of two followed hands is paired with neither, because
    its position does not identify it. The same holds for a followed hand that could
    equally be either of two hands found now.
    """
    pairs: list[tuple[int, int]] = []
    paired_rows: set[int] = set()
    paired_cols: set[int] = set()
    settled_rows: set[int] = set()
    settled_cols: set[int] = set()
    n_rows, n_cols = distance.shape
    for flat in np.argsort(distance, axis=None, kind="stable"):
        r, c = divmod(int(flat), n_cols)
        if not np.isfinite(distance[r, c]):
            break
        if r in settled_rows or c in settled_cols:
            continue
        rivals = [distance[o, c] for o in range(n_rows) if o != r and o not in paired_rows]
        rivals += [distance[r, o] for o in range(n_cols) if o != c and o not in paired_cols]
        if all(rival > distance[r, c] + margin[r, c] for rival in rivals):
            pairs.append((r, c))
            paired_rows.add(r)
            paired_cols.add(c)
        settled_rows.add(r)
        settled_cols.add(c)
    return pairs


def _track_2d(det: Detections2D) -> list[_Track2D]:
    """Follow each hand from frame to frame by the position of its palm.

    A track continues only from one analyzed frame to the next. A hand that is
    missing from a picture starts a new track when it is found again, because the
    other hand can turn up within reach of where it was lost. Deciding which is which
    is left to the 3D tracking, which knows real distances and what came after.
    """
    tracks: list[_Track2D] = []
    open_tracks: list[_Track2D] = []
    for k in range(len(det.time)):
        hands = _hands_in_frame(det, k)
        open_tracks = [track for track in open_tracks if track.frames[-1] == k - 1]
        centers = np.array([_palm_center_px(kp) for kp, _ in hands]).reshape(-1, 2)
        distance = np.full((len(open_tracks), len(hands)), np.inf)
        margin = np.zeros_like(distance)
        for i, track in enumerate(open_tracks):
            size = _span_px(track.keypoints[-1])
            elapsed = float(det.time[k] - det.time[track.frames[-1]])
            d = np.linalg.norm(centers - _palm_center_px(track.keypoints[-1]), axis=1)
            # A hand in the next picture can be the same hand only if it is no farther
            # away than a hand can move in the time between.
            distance[i] = np.where(d <= size * HAND_SPANS_PER_S * elapsed, d, np.inf)
            # Two detections closer than this are one hand to _hands_in_frame, so a
            # smaller difference in distance says nothing about which hand is which.
            margin[i] = SAME_HAND * size
        pairs = _plain_matches(distance, margin)
        for i, h in pairs:
            open_tracks[i].frames.append(k)
            open_tracks[i].keypoints.append(hands[h][0])
            open_tracks[i].labels.append(hands[h][1])
        for h in sorted(set(range(len(hands))) - {h for _, h in pairs}):
            track = _Track2D([k], [hands[h][0]], [hands[h][1]])
            tracks.append(track)
            open_tracks.append(track)
    return [t for t in tracks if det.time[t.frames[-1]] - det.time[t.frames[0]] >= NOISE_S]


# ---------------------------------------------------------------------------
# Step 2: put every camera's tracks on one timeline and reconstruct in 3D
# ---------------------------------------------------------------------------


def _merge_models(kp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Collapse per-model keypoints (models, 21, 2) to one estimate per joint.

    Returns the mean position and the largest distance of any model from it (0 with
    one model). NaN where no model has the joint. Callers never pass two models that
    number the knuckles in opposite orders (see ``_hands_at``).
    """
    with missing_is_fine():
        mean = np.nanmean(kp, axis=0)
        spread = np.nanmax(np.linalg.norm(kp - mean, axis=-1), axis=0)
    return mean, np.nan_to_num(spread)


def _interpolated(time: np.ndarray, frame_time: np.ndarray, kp: np.ndarray, max_gap_s: float) -> np.ndarray:
    """One camera's per-model keypoints of a track (frames, models, 21, 2), interpolated onto the timeline.

    Where a model numbered the knuckles in opposite orders in two consecutive frames,
    its keypoints between them are copied from the nearer frame. Interpolating
    between a hand and its mirror image would give neither.
    """
    out = interpolate_to(time, frame_time, kp, max_gap_s=max_gap_s)
    if len(frame_time) > 1:
        after = np.clip(np.searchsorted(frame_time, time), 1, len(frame_time) - 1)
        nearer = np.where(time - frame_time[after - 1] <= frame_time[after] - time, after - 1, after)
        for m in range(kp.shape[1]):
            turned = np.array([_order(_knuckle_line(kp[j, m]), _knuckle_line(kp[j + 1, m]), _span_px(kp[j])) < 0 for j in range(len(kp) - 1)])
            between = turned[after - 1] & np.isfinite(out[:, m]).any(axis=(1, 2))
            out[between, m] = kp[nearer[between], m]
    return out


def _turned(kp: np.ndarray) -> bool:
    """Whether the two models of a hand (models, 21, 2) number its knuckles in opposite orders (``_order``).

    If so, one of them has mistaken the hand for the other hand, and the mean of the
    two would put every finger between two real ones.
    """
    return kp.shape[0] == 2 and _order(_knuckle_line(kp[0]), _knuckle_line(kp[1]), _span_px(kp)) < 0


def _one_model(kp: np.ndarray, m: int) -> np.ndarray:
    """Per-model keypoints of a hand (models, 21, 2) with only model ``m`` left."""
    alone = np.full_like(kp, np.nan)
    alone[m] = kp[m]
    return alone


def _one_vote(forward: int | None, backward: int | None) -> int | None:
    """The model that the forward and backward comparisons select, or None if they select different ones or neither selects one."""
    votes = {forward, backward} - {None}
    return votes.pop() if len(votes) == 1 else None


class _View:
    """One camera's contribution: geometry plus its tracks resampled to the timeline."""

    def __init__(self, serial: str, camera: Camera, det: Detections2D, rig: RigCalibration, time: np.ndarray):
        self.serial, self.camera = serial, camera
        self.intr = camera.calibration.color
        self.world_from_cam = rig.world_from_camera[serial]
        self.center = self.world_from_cam.t
        self.offset = rig.time_offset_s.get(serial, 0.0)
        own_time = det.time + self.offset
        period = float(np.median(np.diff(own_time))) if len(own_time) > 1 else 0.0
        self.tracks = []  # each (T, models, 21, 2)
        self.labels = []  # each (T, 2): the left/right label of the nearest frame, and the model that gave it (-1: none)
        for track in _track_2d(det):
            frames = np.array(track.frames)
            kp = _interpolated(time, own_time[frames], np.stack(track.keypoints), max_gap_s=2.5 * period)
            if np.isfinite(kp).any():
                self.tracks.append(kp)
                labels = np.array(track.labels)
                seen_at = own_time[frames]
                later = np.clip(np.searchsorted(seen_at, time), 0, len(seen_at) - 1)
                earlier = np.maximum(later - 1, 0)
                self.labels.append(labels[np.where(np.abs(time - seen_at[earlier]) < np.abs(seen_at[later] - time), earlier, later)])
        self._depth_cache: tuple[int, np.ndarray | None] | None = None
        self.unreadable_depth: set[int] = set()  # depth frames whose files could not be read

    def rays_world(self, pixels: np.ndarray) -> np.ndarray:
        return self.world_from_cam.rotate(self.intr.rays(pixels))

    def sees(self, t: float, point_world: np.ndarray) -> bool:
        """True if this camera has a clear view of the given world point at time t.

        "Clear view" means the point projects inside the image and the depth sensor
        measures a surface at that distance, so nothing is in between.
        """
        in_camera = self.world_from_cam.inverse().apply(point_world)
        pixel = self.intr.project(in_camera)
        if not np.isfinite(pixel).all() or not self.intr.contains(pixel, margin=10):
            return False
        seen = float(self.depth_at(t, pixel[None])[0])
        return bool(np.isfinite(seen) and abs(seen - in_camera[2]) < OCCLUDER_MARGIN_M)

    def depth_at(self, t: float, pixels: np.ndarray) -> np.ndarray:
        """Robust depth (color-frame z, meters) at each of the given pixels (..., 2).

        NaN where no depth frame is near ``t``, or where that frame's file cannot be
        read. A damaged file is treated as an instant at which the sensor measured
        nothing, as in the calibration and the task step, and is recorded in
        ``unreadable_depth``.
        """
        j, gap = self.camera.depth_index_at(t - self.offset)
        if abs(gap) > 0.05:
            return np.full(pixels.shape[:-1], np.nan)
        if self._depth_cache is None or self._depth_cache[0] != j:
            try:
                self._depth_cache = (j, self.camera.read_depth(j))
            except RecordingError:
                self.unreadable_depth.add(j)
                self._depth_cache = (j, None)
        if self._depth_cache[1] is None:
            return np.full(pixels.shape[:-1], np.nan)
        grid = np.stack(np.meshgrid(np.arange(-4, 5, 2), np.arange(-4, 5, 2)), axis=-1).reshape(-1, 2)
        samples = self.camera.calibration.depth_at_color_pixels(self._depth_cache[1], pixels[..., None, :] + grid)
        enough = np.isfinite(samples).sum(axis=-1) >= 8
        with missing_is_fine():
            return np.where(enough, np.nanpercentile(samples, 30, axis=-1), np.nan)


def _pair_gap(view_a: _View, kp_a: np.ndarray, view_b: _View, kp_b: np.ndarray) -> tuple[float, float]:
    """How well two cameras' keypoints of a hand meet: the median distance by which their rays to the same joints miss, and the hand's span there.

    The span is the larger of the two cameras' spans across the line of sight
    (``_span_across_m``), at the place the rays meet.
    """
    mean_a, _ = _merge_models(kp_a)
    mean_b, _ = _merge_models(kp_b)
    both = np.isfinite(mean_a).all(-1) & np.isfinite(mean_b).all(-1)
    if both.sum() < 5:
        return np.inf, np.nan
    origins = np.stack([np.broadcast_to(view_a.center, (both.sum(), 3)), np.broadcast_to(view_b.center, (both.sum(), 3))])
    directions = np.stack([view_a.rays_world(mean_a[both]), view_b.rays_world(mean_b[both])])
    points, rms = closest_point_to_rays(origins, directions)
    return float(2.0 * np.nanmedian(rms)), max(_span_across_m(view_a, kp_a, points), _span_across_m(view_b, kp_b, points))


def _reconstruct_two_views(view_a: _View, kp_a: np.ndarray, view_b: _View, kp_b: np.ndarray, t: float):
    """Triangulate one hand from two cameras. Returns xyz, error_mm, occluded."""
    n_models = kp_a.shape[0]
    origins = np.stack([np.broadcast_to(view_a.center, (21, 3)), np.broadcast_to(view_b.center, (21, 3))])

    def triangulate(pa: np.ndarray, pb: np.ndarray):
        points, rms = closest_point_to_rays(origins, np.stack([view_a.rays_world(pa), view_b.rays_world(pb)]))
        return points, 2.0 * rms

    # One answer per model where that model saw the joint in both cameras, plus one
    # from the models' mean positions, which also covers a joint that each camera
    # only has from a different model.
    per_model = [triangulate(kp_a[m], kp_b[m]) for m in range(n_models)]
    mean_a, _ = _merge_models(kp_a)
    mean_b, _ = _merge_models(kp_b)
    xyz, gap = triangulate(mean_a, mean_b)

    spread = np.full(21, TYPICAL_MODEL_SPREAD_M)
    if n_models >= 2:
        stacked = np.stack([p for p, _ in per_model])  # (models, 21, 3)
        have = np.isfinite(stacked).all(-1)
        both = have.sum(axis=0) >= 2
        with missing_is_fine():
            center = np.nanmean(stacked, axis=0)
            distance = np.nanmax(np.linalg.norm(stacked - center, axis=-1), axis=0) * 2.0
        spread[both] = distance[both]
        # Where the models clearly disagree, one of them is on the wrong finger or
        # on an object. Keep the one whose rays meet better.
        gaps = np.stack([g for _, g in per_model])
        split = both & (distance > 0.012)
        if split.any():
            better = np.nanargmin(np.where(have, gaps, np.inf), axis=0)
            xyz[split] = stacked[better[split], split]
            gap[split] = gaps[better[split], split]

    focal = np.array([view_a.intr.fx, view_b.intr.fx])
    pixel_term = position_sd(np.stack([view_a.center, view_b.center]), xyz, np.full(2, PIXEL_SD), focal)
    error = np.sqrt((gap / 2.0) ** 2 + (spread / 2.0) ** 2 + pixel_term**2)

    # Is something nearer to a camera than the joint, hiding it? Then that camera's
    # keypoint was the model's guess, and the triangulated position is less certain.
    occluded = np.zeros(21, dtype=bool)
    for view, mean in ((view_a, mean_a), (view_b, mean_b)):
        seen = view.depth_at(t, np.nan_to_num(mean, nan=-100.0))
        expected = view.world_from_cam.inverse().apply(xyz)[:, 2]
        with np.errstate(invalid="ignore"):
            occluded |= seen < expected - OCCLUDER_MARGIN_M
    error = np.where(occluded, np.sqrt(error**2 + 0.010**2), error)
    return xyz, error * 1000.0, occluded


def _reconstruct_one_view(view: _View, kp: np.ndarray, t: float):
    """Place one hand in 3D from a single camera and its depth sensor."""
    mean, spread_px = _merge_models(kp)
    z = view.depth_at(t, np.nan_to_num(mean, nan=-100.0))
    z[~np.isfinite(mean).all(-1)] = np.nan
    # Depth read at a keypoint sometimes lands on the table behind a finger or on an
    # object in front of it. A joint cannot be far from the rest of its own hand, so
    # readings more than 12 cm from the median depth of the palm joints (of all the
    # joints where no palm joint has a depth) are discarded. (12 cm is generous for
    # the largest adult hand; it is a bound on the size of a hand, not on its shape.)
    with missing_is_fine():
        median_z = np.nanmedian(z[list(PALM)]) if np.isfinite(z[list(PALM)]).any() else np.nanmedian(z)
        z[np.abs(z - median_z) > 0.12] = np.nan
    xyz = view.world_from_cam.apply(view.intr.deproject(mean, z))
    lateral = z * np.hypot(PIXEL_SD, spread_px) / view.intr.fx
    # Along the ray: sensor noise, plus about a centimeter for not knowing how far
    # behind the visible skin the joint center lies.
    along = np.hypot(depth_noise_m(z), 0.010)
    error = np.sqrt(lateral**2 + along**2 + TYPICAL_MODEL_SPREAD_M**2)
    return xyz, error * 1000.0


def _span_across_m(view: _View, kp: np.ndarray, xyz: np.ndarray) -> float:
    """Span of a hand across one camera's line of sight, meters: its span in the image at the distance of its reconstruction.

    It is never more than the hand's span. Unlike a distance along the line of sight,
    it does not depend on the depth sensor's reading at each joint.
    """
    with missing_is_fine():
        distance = np.linalg.norm(np.nanmedian(xyz, axis=0) - view.center)
    return float(_span_px(kp) * distance / view.intr.fx)


class _Reading(NamedTuple):
    """One hand at one instant as reconstructed from one set of keypoints."""

    xyz: np.ndarray  # (21, 3) world frame, meters, NaN where missing
    error_mm: np.ndarray  # (21,) estimated position error
    state: np.ndarray  # (21,) one of MISSING, TWO_VIEWS, ONE_VIEW
    occluded: np.ndarray  # (21,) True where a camera's view of the joint was blocked
    # Per camera serial, the line from the little-finger knuckle to the index knuckle in
    # that camera's picture (_knuckle_line), the hand's span there, and the detector's
    # left/right label of what was used (0 where none). Together they record the
    # knuckle order in which the hand was seen.
    knuckles: dict


class _Sighting(NamedTuple):
    """One hand reconstructed at one instant."""

    xyz: np.ndarray
    error_mm: np.ndarray
    state: np.ndarray
    occluded: np.ndarray
    knuckles: dict  # as in _Reading
    handed: list[float]  # the left/right labels the detectors gave it at this instant (0 where none)
    unconfirmed: bool  # seen by one camera, at a spot another camera had a clear view of and saw no hand
    span_m: float  # see _span_m
    # The image tracks it was reconstructed from, as (camera, track) index pairs
    # (_View.tracks). They show which hand each camera followed there.
    sources: frozenset
    # Filled where a camera's two models numbered the hand's knuckles in opposite
    # orders (_turned) and the other camera did not settle which was right. ``readings``
    # holds the hand as each model alone has it (by model index), for _settle_readings
    # to choose from. ``named`` is the left/right label one of them gave and the index
    # of that model (0.0, -1 where none). Until one is chosen, the sighting is the
    # reading with more joints known (_fuller).
    readings: tuple[_Reading, ...] = ()
    named: tuple[float, int] = (0.0, -1)


def _seen_by_two(view_a: _View, kp_a: np.ndarray, label_a: float, view_b: _View, kp_b: np.ndarray, label_b: float, t: float) -> _Reading:
    """A hand from two cameras' keypoints and the labels that go with them."""
    xyz, error, occluded = _reconstruct_two_views(view_a, kp_a, view_b, kp_b, t)
    state = np.where(np.isfinite(xyz).all(-1), TWO_VIEWS, MISSING).astype(np.uint8)
    # Joints one camera did not report can still come from the other's depth.
    for view, kp in ((view_a, kp_a), (view_b, kp_b)):
        if (state == MISSING).any():
            single, single_error = _reconstruct_one_view(view, kp, t)
            fill = (state == MISSING) & np.isfinite(single).all(-1)
            xyz[fill], error[fill], state[fill] = single[fill], single_error[fill], ONE_VIEW
    return _Reading(xyz, error, state, occluded, {view_a.serial: (_knuckle_line(kp_a), _span_px(kp_a), label_a),
                                                  view_b.serial: (_knuckle_line(kp_b), _span_px(kp_b), label_b)})


def _seen_by_one(view: _View, kp: np.ndarray, label: float, t: float) -> _Reading:
    """A hand from one camera's keypoints, the label that goes with them, and its depth."""
    xyz, error = _reconstruct_one_view(view, kp, t)
    state = np.where(np.isfinite(xyz).all(-1), ONE_VIEW, MISSING).astype(np.uint8)
    return _Reading(xyz, error, state, np.zeros(21, bool), {view.serial: (_knuckle_line(kp), _span_px(kp), label)})


def _fuller(readings: tuple[_Reading, ...]) -> _Reading:
    """Of two readings of a hand, the one with more joints known (the first on a tie).

    It represents the hand only for tracking. Either reading puts the palm in the
    same place, because a mirror image does not move the palm. Its shape does not
    count toward the hand's side (``_side_of``), and ``_settle_readings`` replaces it.
    """
    return max(readings, key=lambda reading: int((reading.state != MISSING).sum()))


def _common(readings: tuple[_Reading, ...]) -> _Reading:
    """What two readings of a hand agree on.

    A joint that the two place within SAME_JOINT of the hand's span of each other is
    put midway between them, with the larger of their errors. Every other joint is
    missing. Two readings by models that number the knuckles in opposite orders
    agree on the wrist and the middle finger, which a mirror image does not move.
    They agree on nothing that shows the order of the knuckles.
    """
    a, b = readings
    with missing_is_fine():
        span = np.nanmax([_span_m(a.xyz), _span_m(b.xyz)])
    with np.errstate(invalid="ignore"):
        agree = np.linalg.norm(a.xyz - b.xyz, axis=-1) <= SAME_JOINT * span
    xyz = np.where(agree[:, None], (a.xyz + b.xyz) / 2.0, np.nan)
    error = np.where(agree, np.maximum(a.error_mm, b.error_mm), np.nan)
    # One camera's depth (ONE_VIEW) is the weaker of the two ways a joint is placed.
    state = np.where(agree, np.maximum(a.state, b.state), MISSING).astype(np.uint8)
    return _Reading(xyz, error, state, agree & (a.occluded | b.occluded), {})


def _hands_at(views: list[_View], k: int, t: float) -> list[_Sighting]:
    """Reconstruct every hand visible at timeline index ``k``.

    Hands are first paired between the two cameras by how well their rays meet
    (MATCH_GAP_SPANS). A hand in one camera whose keypoints do not line up with any
    hand in the other (fingers confused during a fast or half-hidden movement) is
    paired by position instead. If the two cameras' depth sensors put two hands
    closer together than two hands can be (ONE_HAND_SPANS of the larger of the two as
    each camera sees it), they are the same hand. The poor agreement of their
    keypoints then shows up in that hand's error estimate. One hand can still come
    out twice here. ``_without_repeats`` keeps one of them once the size of the
    recording's hands is known.

    Where a camera's two models number the knuckles of a hand in opposite orders
    (``_turned``), the two are never averaged. If the other camera sees the hand, it
    decides which model to believe: the one whose rays meet the other camera's
    plainly better (RAYS_DECIDE_M). Otherwise the hand's track decides, once it is
    known (``_settle_readings``).
    """
    present = [[i for i, track in enumerate(view.tracks) if np.isfinite(track[k]).any()] for view in views]
    observed = [[(view.tracks[i][k], view.labels[i][k]) for i in here] for view, here in zip(views, present)]
    undecided = [[_turned(kp) for kp, _ in camera] for camera in observed]
    # The ways of reading each camera's hand: all its models together or, where two of
    # them number the knuckles in opposite orders, each of the two alone. A model
    # alone carries the label only if it is the one that gave it.
    ways = [[[(_one_model(kp, m), label if model == m else 0.0) for m in (0, 1)] if turned else [(kp, label)]
             for (kp, (label, model)), turned in zip(camera, turned_here)] for camera, turned_here in zip(observed, undecided)]
    # What each camera's hand is reconstructed from, and its label. An undecided hand
    # is placed by its first reading until its readings are compared. Either reading
    # puts the palm in the same place, because a mirror image does not move the palm.
    # Its label does not count toward the hand's side (``vote``).
    seen = [[hand_ways[0] for hand_ways in camera] for camera in ways]

    def vote(v: int, n: int) -> float:
        # A model that numbers the knuckles of a hand in the opposite order from the
        # other model has mistaken it for the other hand, and may name the other
        # side as well. The label comes from one of the two models, and here it is
        # not known whether that model is the mistaken one. So the label of a hand
        # whose models disagree is not used until it is settled which model to believe.
        return 0.0 if undecided[v][n] else seen[v][n][1]

    hands: list[_Sighting] = []
    paired: list[tuple[int, int]] = []
    if len(views) >= 2 and observed[0] and observed[1]:
        meet = [[np.array([[_pair_gap(views[0], a, views[1], b) for b, _ in ways_b] for a, _ in ways_a]) for ways_b in ways[1]]
                for ways_a in ways[0]]
        gaps = [[m[..., 0] for m in row] for row in meet]
        gap = np.array([[g.min() for g in row] for row in gaps])
        rows, cols = linear_sum_assignment(np.where(np.isfinite(gap), gap, 1e3))
        paired = [(r, c) for r, c in zip(rows, cols)
                  if gap[r, c] < MATCH_GAP_SPANS * meet[r][c].reshape(-1, 2)[np.argmin(gaps[r][c]), 1]]
        for r, c in paired:
            best = np.unravel_index(np.argmin(gaps[r][c]), gaps[r][c].shape)
            for v, n, other in ((0, r, gaps[r][c][1 - best[0]] if undecided[0][r] else None),
                                (1, c, gaps[r][c][:, 1 - best[1]] if undecided[1][c] else None)):
                if other is not None and other.min() >= gaps[r][c].min() + RAYS_DECIDE_M:
                    seen[v][n], undecided[v][n] = ways[v][n][best[v]], False

        left_a = [r for r in range(len(observed[0])) if r not in {p[0] for p in paired}]
        left_b = [c for c in range(len(observed[1])) if c not in {p[1] for p in paired}]
        if left_a and left_b:
            alone = [[_reconstruct_one_view(views[v], seen[v][n][0], t)[0] for n in left] for v, left in ((0, left_a), (1, left_b))]
            apart = np.array([[np.linalg.norm(_palm_center(a) - _palm_center(b)) for b in alone[1]] for a in alone[0]])
            near = np.array([[ONE_HAND_SPANS * max(_span_across_m(views[0], seen[0][r][0], a), _span_across_m(views[1], seen[1][c][0], b))
                              for c, b in zip(left_b, alone[1])] for r, a in zip(left_a, alone[0])])
            apart = np.where(np.isfinite(apart), apart, 1e3)
            for i, j in zip(*linear_sum_assignment(apart)):
                if apart[i, j] < near[i, j]:
                    paired.append((left_a[i], left_b[j]))

    for r, c in paired:
        (_, label_a), (_, label_b) = observed[0][r], observed[1][c]
        readings: tuple[_Reading, ...] = ()
        named = (0.0, -1)
        if undecided[0][r]:
            # Each reading of the first camera's hand, with the reading of the second
            # camera's hand that meets it best.
            readings = tuple(_seen_by_two(views[0], *ways[0][r][m], views[1],
                                          *(ways[1][c][int(np.argmin(gaps[r][c][m]))] if undecided[1][c] else seen[1][c]), t) for m in (0, 1))
            named = (float(label_a[0]), int(label_a[1]))
        elif undecided[1][c]:
            readings = tuple(_seen_by_two(views[0], *seen[0][r], views[1], *ways[1][c][m], t) for m in (0, 1))
            named = (float(label_b[0]), int(label_b[1]))
        hand = _fuller(readings) if readings else _seen_by_two(views[0], *seen[0][r], views[1], *seen[1][c], t)
        span = _span_m(hand.xyz)
        if not np.isfinite(span):
            span = max(_span_across_m(views[0], seen[0][r][0], hand.xyz), _span_across_m(views[1], seen[1][c][0], hand.xyz))
        hands.append(_Sighting(*hand, [vote(0, r), vote(1, c)], False, span, frozenset({(0, present[0][r]), (1, present[1][c])}), readings, named))

    taken = [{p[0] for p in paired}, {p[1] for p in paired}]
    for v, view in enumerate(views):
        for n, (kp, (label, model)) in enumerate(observed[v]):
            if v < 2 and n in taken[v]:
                continue
            readings = tuple(_seen_by_one(view, *way, t) for way in ways[v][n]) if undecided[v][n] else ()
            hand = _fuller(readings) if readings else _seen_by_one(view, *seen[v][n], t)
            center = _palm_center(hand.xyz)
            # Fewer than five joints with a depth reading are not enough to place a hand.
            if (hand.state != MISSING).sum() < 5 or not np.isfinite(center).all():
                continue
            # The same hand must not become two hands. A detection is a repeat of a
            # hand already reconstructed if that hand, projected into this camera,
            # falls on the detection. (Comparing in the image is exact; comparing 3D
            # positions would be thrown off by the depth error of a fast-moving hand.)
            reach_px = SAME_HAND * _span_px(kp)
            projected = [view.intr.project(view.world_from_cam.inverse().apply(_palm_center(h.xyz))) for h in hands]
            if any(np.isfinite(q).all() and np.linalg.norm(q - _palm_center_px(kp)) < reach_px for q in projected):
                continue
            # Did another camera look straight at this spot and find no hand?
            unconfirmed = any(other.sees(t, center) for other in views if other is not view)
            span = _span_m(hand.xyz)
            if not np.isfinite(span):
                span = _span_across_m(view, seen[v][n][0], hand.xyz)
            hands.append(_Sighting(*hand, [vote(v, n)], unconfirmed, span, frozenset({(v, present[v][n])}), readings,
                                   (float(label), int(model)) if readings else (0.0, -1)))
    return hands


def _without_repeats(hands: list[_Sighting], size_m: float) -> list[_Sighting]:
    """Keep one reconstruction of each hand.

    Two different hands cannot have their palm centers within ONE_HAND_SPANS of the
    smaller one's span of each other, so reconstructions that close are one hand found
    twice (two cameras' pairs of detections of it, or a detection the models disagreed
    on). The span used is the reconstruction's own where two cameras measured it
    (``_measured_span``), but no more than ``size_m``, the span of the recording's
    hands. Where two cameras did not measure it, the span is ``size_m``. A child's two
    hands are therefore judged by their own size even when an adult's hands are in
    view. Among reconstructions of one hand, the one with the most joints seen by two
    cameras is kept, and on a tie the one with the most joints known at all. It takes
    over the image tracks (``sources``) of the ones dropped.
    """
    hands = list(hands)
    quality = [((h.state == TWO_VIEWS).sum(), (h.state != MISSING).sum()) for h in hands]
    spans = [np.nanmin([size_m, _measured_span(h)]) for h in hands]
    kept: list[int] = []
    for n in sorted(range(len(hands)), key=lambda n: quality[n], reverse=True):
        center = _palm_center(hands[n].xyz)
        same = [i for i, other in enumerate(kept)
                if np.linalg.norm(center - _palm_center(hands[other].xyz)) < ONE_HAND_SPANS * min(spans[n], spans[other])]
        if same:
            hands[kept[same[0]]] = hands[kept[same[0]]]._replace(sources=hands[kept[same[0]]].sources | hands[n].sources)
        else:
            kept.append(n)
    return [hands[n] for n in kept]


def _measured_span(hand: _Sighting) -> float:
    """A reconstruction's span if two cameras saw all five palm joints, which is where it is measured best; NaN otherwise.

    With one camera's depth the span is too uncertain to tell hands apart (see SIZE_RATIOS).
    """
    return hand.span_m if (hand.state[list(PALM)] == TWO_VIEWS).all() else np.nan


# ---------------------------------------------------------------------------
# Step 3: follow hands in 3D and decide which is which
# ---------------------------------------------------------------------------


def _palm_center(xyz: np.ndarray) -> np.ndarray:
    with missing_is_fine():
        return np.nanmean(xyz[..., list(PALM), :], axis=-2)


# Fingertips have to be out of the plane of the palm by at least this fraction of
# the palm's length (wrist to index knuckle) before a frame counts as evidence for
# left or right. A flat hand is within measurement noise of its own mirror image.
MIN_CURL = 0.1
# How one-sided the evidence must be to name a side. The mean of the votes must be
# at least this far from 0. A shape vote is +1 (right) or -1 (left); a detector's
# label has the same sign, scaled by the detector's confidence.
CLEAR_SIDE = 0.3


def chirality(xyz: np.ndarray) -> float:
    """Left/right from the 3D shape alone: positive = right hand, negative = left.

    Take the palm's normal from wrist, index knuckle and little-finger knuckle. On a
    right hand that normal points out of the palm; on a left hand, out of the back.
    Fingers normally curl toward the palm, so the side of the palm plane the
    fingertips are on shows which way the palm faces. Each frame in which the
    fingers are bent enough casts one vote. The result is the balance of votes,
    from -1 (all left) to +1 (all right), and 0 when no frame could vote.

    The shape cannot distinguish a hand with fingers bent backward (hyperextension, as
    in some dystonic postures) from the other hand with fingers bent forward, because
    the two are mirror images. That is why ``decide_side`` does not let it overrule
    the detector's own label.

    ``xyz`` is (T, 21, 3).
    """
    votes = _shape_votes(xyz)
    return float(votes.mean()) if len(votes) else 0.0


def _shape_votes(xyz: np.ndarray) -> np.ndarray:
    """The votes of ``chirality``: +1 (right) or -1 (left) for each frame of (T, 21, 3) whose fingers are bent enough (MIN_CURL)."""
    v_index = xyz[:, 5] - xyz[:, 0]
    v_little = xyz[:, 17] - xyz[:, 0]
    normal = np.cross(v_index, v_little)
    with missing_is_fine():  # frames without fingertips
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        curl = np.nanmean(xyz[:, [8, 12, 16, 20]], axis=1) - np.nanmean(xyz[:, list(KNUCKLES)], axis=1)
        out_of_plane = (normal * curl).sum(axis=1) / np.linalg.norm(v_index, axis=1)
    return np.sign(out_of_plane[np.isfinite(out_of_plane) & (np.abs(out_of_plane) >= MIN_CURL)])


def decide_side(shape: float, label: float) -> tuple[str, dict]:
    """Left or right, from the hand's 3D shape and the detector's label.

    The two are independent: one is geometry, the other the detector's reading of
    the image. Either may give no answer (a hand that stays flat; a hand the labeling
    model never saw). When both answer and agree, or only one answers, that is the
    side. When they contradict each other the side is "unknown" and the clinician
    is asked, because each can be wrong in its own way: the shape for fingers bent
    backward, the label for a hand that looks unlike those the model was trained on.
    """
    from_shape = np.sign(shape) if abs(shape) >= CLEAR_SIDE else 0.0
    from_label = np.sign(label) if abs(label) >= CLEAR_SIDE else 0.0
    agree = None if 0.0 in (from_shape, from_label) else bool(from_shape == from_label)
    vote = 0.0 if agree is False else (from_shape or from_label)
    side = "right" if vote > 0 else "left" if vote < 0 else "unknown"
    return side, {"shape": round(float(shape), 2), "detector_label": round(float(label), 2), "agree": agree}


def build_skeleton(cameras: dict[str, Camera], detections: dict[str, Detections2D], rig: RigCalibration) -> Skeleton3D:
    """Reconstruct every hand of a recording in the world frame."""
    linked = [s for s in rig.linked if s in cameras]
    if rig.reference not in linked:
        linked = [rig.reference]
    # One regular timeline at the reference camera's frame rate, from the first frame
    # of any linked camera to the last. Every camera's keypoints are interpolated
    # onto it, because the cameras do not expose at the same instants.
    step = float(np.median(np.diff(detections[rig.reference].time)))
    shifted = {s: detections[s].time + rig.time_offset_s.get(s, 0.0) for s in linked}
    time = np.arange(min(t[0] for t in shifted.values()), max(t[-1] for t in shifted.values()) + step / 2, step)
    views = [_View(s, cameras[s], detections[s], rig, time) for s in linked]
    # At each instant, match hands across cameras and reconstruct each. Then link them in time.
    found = [_hands_at(views, k, float(t)) for k, t in enumerate(time)]
    followed = [frozenset((v, i) for v, view in enumerate(views) for i, track in enumerate(view.tracks) if np.isfinite(track[k]).any())
                for k in range(len(time))]
    skeleton = _hands_over_time(found, followed, time, linked)
    skeleton.unreadable_depth = {view.serial: len(view.unreadable_depth) for view in views if view.unreadable_depth}
    return skeleton


def _hands_over_time(found: list[list[_Sighting]], followed: list[frozenset], time: np.ndarray, linked: list[str]) -> Skeleton3D:
    """Follow the hands reconstructed at each instant (``_hands_at``) through the recording.

    ``followed`` holds, per instant, the image tracks that had a hand there (in the
    form of ``_Sighting.sources``), whether or not that hand was reconstructed.
    """
    step = float(np.median(np.diff(time)))
    size_m, size_from = _hand_size(found)
    found = [_without_repeats(hands, size_m) for hands in found]
    pieces = _without_strays(_cut_where_doubtful(_follow(found, followed, time, size_m), time, size_m), time, size_m)
    tracks = _join_fragments(pieces, time, size_m, _space_of(found, size_m))
    rejected_s = 0.0
    for track in tracks:
        _settle_readings(track, time, size_m)
        false = _false_sightings(track, time)
        rejected_s += float(false.sum()) * step
        _forget(track, false)
    hands3d = [_finish_track(track, time) for track in tracks]
    # The hand present longest comes first. It is nearly always the one being tested.
    hands3d = sorted((h for h in hands3d if h is not None), key=lambda h: -int(h.present.sum()))
    return Skeleton3D(time=time, hands=hands3d, cameras_used=linked, rejected_s=rejected_s, hand_size_m=size_m,
                      hand_size_from=size_from)


def _span_m(xyz: np.ndarray) -> float:
    """Span of one reconstructed hand (21, 3), meters: the largest distance between two of its palm joints; NaN with fewer than two."""
    palm = xyz[list(PALM)]
    palm = palm[np.isfinite(palm).all(axis=1)]
    return float(np.linalg.norm(palm[:, None] - palm[None], axis=-1).max()) if len(palm) >= 2 else np.nan


def _hand_size(found: list[list[_Sighting]]) -> tuple[float, dict]:
    """The size of the hands in a recording, meters, from every hand reconstructed at every instant, and what it is based on.

    The size is the median span. It sets how far a hand can move in a given time and
    how close two hands can be. A single reconstruction is not reliable enough,
    because one camera alone can put a joint at the wrong depth. The span is used
    because, for a hand seen by one camera, it does not collapse when the fingers
    point at the camera, as the hand's length does.
    """
    hands = [h for at in found for h in at if np.isfinite(h.span_m)]
    # A span measured without one of the palm joints can be shorter than the hand's
    # (the knuckle row alone is 0.78 of it). So if any hands have all five, only those count.
    whole = [h for h in hands if (h.state[list(PALM)] != MISSING).all()]
    spans = np.array([h.span_m for h in whole or hands])
    two = np.array([(h.state == TWO_VIEWS).any() for h in whole or hands])
    if not len(spans):
        return np.nan, {"reconstructions": 0}
    return float(np.median(spans)), {"reconstructions": int(len(spans)), "seen_by_two_cameras": round(float(two.mean()), 2),
                                     "middle_half_m": [round(float(q), 4) for q in np.percentile(spans, [25, 75])]}


def _space_of(found: list[list[_Sighting]], size_m: float) -> float:
    """The space the hands of a recording were seen in, cubic meters: the box holding the palm centers of all but the
    farthest 1% of hands found on each side along each axis, and at least a hand's span (``size_m``) across.

    A box around every palm center would be set by the few reconstructions farthest
    out, such as a depth read beyond the hand, and could be many times too large.
    Leaving out a small share on each side removes those without cutting into the
    space the hands really used.
    """
    centers = np.array([_palm_center(h.xyz) for at in found for h in at]).reshape(-1, 3)
    centers = centers[np.isfinite(centers).all(axis=1)]
    if not len(centers):
        return size_m**3
    extent = np.percentile(centers, 99, axis=0) - np.percentile(centers, 1, axis=0)
    return float(np.prod(np.maximum(extent, size_m)))


def _palm_error_m(error_mm: np.ndarray) -> float:
    """Stated error of a hand's palm center, meters: the typical error of its palm joints."""
    with missing_is_fine():
        return float(np.nanmedian(error_mm[list(PALM)])) / 1000.0


def _new_track(n: int) -> dict:
    return {"xyz": np.full((n, 21, 3), np.nan), "error": np.full((n, 21), np.nan), "state": np.zeros((n, 21), np.uint8),
            "occluded": np.zeros((n, 21), bool), "unconfirmed": np.zeros(n, bool), "seen": np.zeros(n, bool),
            "span": np.full(n, np.nan), "handed": {}, "sources": {}, "knuckles": {}, "readings": {}}


# What a track holds per instant, as arrays over the timeline and as entries by instant.
_ARRAYS = ("xyz", "error", "state", "occluded", "unconfirmed", "seen", "span")
_ENTRIES = ("handed", "sources", "knuckles", "readings")


def _store(track: dict, k: int, hand: _Sighting) -> None:
    track["xyz"][k], track["error"][k], track["state"][k], track["occluded"][k] = hand.xyz, hand.error_mm, hand.state, hand.occluded
    track["unconfirmed"][k], track["seen"][k] = hand.unconfirmed, True
    # The span counts only where two cameras saw all five palm joints (NaN otherwise).
    track["span"][k] = _measured_span(hand)
    track["handed"][k] = [v for v in hand.handed if v != 0.0]
    track["sources"][k] = hand.sources
    if hand.readings:
        track["readings"][k] = (hand.readings, hand.named)
    else:
        track["knuckles"][k] = hand.knuckles


def _link(distance, size_m: float, elapsed_s, error_a, error_b) -> tuple[np.ndarray, np.ndarray]:
    """Whether sightings at two places can be one hand. Returns the distances, infinite where out of reach, and the margin.

    ``distance`` is the distance between the two places, ``size_m`` the span of the
    hand, ``elapsed_s`` the time between the two sightings, and ``error_a`` and
    ``error_b`` the stated errors of the two places. The reach is how far a hand of
    that size can move in that time, plus what the errors of the two places can add.
    The margin is the error part alone.
    """
    margin = ERROR_BOUND * np.hypot(error_a, error_b)
    return np.where(distance <= HAND_SPANS_PER_S * size_m * elapsed_s + margin, distance, np.inf), margin


def _follow(found: list[list[_Sighting]], followed: list[frozenset], time: np.ndarray, size_m: float) -> list[dict]:
    """Link the hands reconstructed at each instant into pieces, each a hand followed without a break.

    A hand found now continues a piece that was seen at the previous instant if three
    conditions hold. A hand could have moved from there to here in the time between.
    Neither of the two has another candidate about as near (``_plain_matches``). And
    the cameras' image tracks do not show that they are two hands.

    The image tracks show two hands when no camera tracked the one into the other
    (the two share no 2D track, ``_Sighting.sources``) while a camera still tracked
    the piece's hand elsewhere, or had earlier tracked the hand found now elsewhere.
    An example is the other hand, found at the same instant the 3D reconstruction lost
    this one. Also, a hand that no camera tracked from the one place to the other is
    not treated as the same hand if it moved farther than two hands can be apart
    (ONE_HAND_SPANS). A camera's track that ends just as another begins can be its
    view of another hand, or of something else.

    In each of these cases the hand found now starts a new piece. Whether it is the
    same hand is left to ``_join_fragments``, which also knows what came after.
    ``followed`` is as in ``_hands_over_time``.
    """
    tracks: list[dict] = []
    previous: list[dict] = []  # the pieces seen at the instant before
    for k, hands in enumerate(found):
        # A reconstruction whose palm is uncertain by more than the span of a hand
        # (its depth read beyond the hand, on the floor or a wall) does not say where
        # the hand is. It is left out.
        hands = [h for h in hands if np.isfinite(_palm_center(h.xyz)).all() and _palm_error_m(h.error_mm) <= size_m]
        centers = np.array([_palm_center(h.xyz) for h in hands]).reshape(-1, 3)
        errors = np.array([_palm_error_m(h.error_mm) for h in hands])
        distance = np.full((len(previous), len(hands)), np.inf)
        margin = np.zeros_like(distance)
        for i, track in enumerate(previous):
            reachable, margin[i] = _link(np.linalg.norm(centers - _palm_center(track["xyz"][k - 1]), axis=1), size_m,
                                         float(time[k] - time[k - 1]), _palm_error_m(track["error"][k - 1]), errors)
            was = track["sources"][k - 1]
            two = [not (h.sources & was) and bool((was & followed[k]) or (h.sources & followed[k - 1]) or step > ONE_HAND_SPANS * size_m)
                   for h, step in zip(hands, np.linalg.norm(centers - _palm_center(track["xyz"][k - 1]), axis=1))]
            distance[i] = np.where(two, np.inf, reachable)
        pairs = _plain_matches(distance, margin)
        continued = [previous[i] for i, _ in pairs]
        for (_, h), track in zip(pairs, continued):
            _store(track, k, hands[h])
        for h in sorted(set(range(len(hands))) - {h for _, h in pairs}):
            continued.append(_new_track(len(time)))
            _store(continued[-1], k, hands[h])
            tracks.append(continued[-1])
        previous = continued
    return tracks


def _false_sightings(track: dict, time: np.ndarray) -> np.ndarray:
    """(T,) True where a track holds a detector seeing a hand where there is none (a row of pegs, a sleeve fold).

    Two cameras allow a direct test, because a real hand in front of both cameras is
    found by both at least occasionally. A track is judged stretch by stretch, where
    a stretch has no gap too long to bridge. Whole tracks are not judged, because
    joining what was lost and found again can combine the flickers of one false
    detection, or merge them into a hand. A stretch is false only if all of this
    holds:

    * it was never confirmed by a second camera;
    * for more than 70% of it the other camera had a clear view of the spot;
    * it lasted under three seconds.

    The time limit protects a real hand that one camera's detector cannot recognize
    (in an unusual posture, for example). Such a hand persists, while false
    detections flicker.
    """
    false = np.zeros(len(time), dtype=bool)
    at = np.flatnonzero(track["seen"])
    for stretch in np.split(at, np.flatnonzero(np.diff(time[at]) > MAX_BRIDGE_S) + 1):
        if len(stretch) and not (track["state"][stretch] == TWO_VIEWS).any():
            false[stretch] = track["unconfirmed"][stretch].mean() > 0.7 and time[stretch[-1]] - time[stretch[0]] < 3.0
    return false


def _forget(track: dict, instants: np.ndarray) -> None:
    """Remove everything a track holds at the given instants (T,), including its left/right labels there."""
    track["xyz"][instants], track["error"][instants], track["state"][instants] = np.nan, np.nan, MISSING
    track["occluded"][instants], track["unconfirmed"][instants], track["seen"][instants] = False, False, False
    track["span"][instants] = np.nan
    for k in np.flatnonzero(instants):
        for key in _ENTRIES:
            track[key].pop(k, None)


def _settle_readings(track: dict, time: np.ndarray, size_m: float) -> None:
    """Choose which model to believe at the instants where a hand's two models numbered its knuckles in opposite orders.

    The track gives the hand's side (``_side_of``), from every instant at which the
    numbering was not in question. A model that gave the hand the label of the other
    side is the one that mistook it for the other hand, so the other model is chosen
    (see ``vote`` in ``_hands_at``).

    Where the label does not decide, the right model is the one that keeps the order
    the hand's knuckles had in that camera's picture at the nearest settled instants
    of the track. The comparison runs forward from the settled instants before and
    backward from those after. A settled instant is used only if it is within a
    bridged gap (MAX_BRIDGE_S), because in a longer gap the hand could have turned
    over. An instant whose label names the other side is not used as a reference,
    because both models can mistake a hand for the other hand at once. Where the two
    directions select different models, or neither selects one, the track keeps only
    what the two models agree on (``_common``).

    A mirror image does not move the palm. Where the two readings put the palm
    farther apart than two hands can be (ONE_HAND_SPANS of the hands' span,
    ``size_m``), one model's keypoints lay on something else and its depth was read
    there. The track then keeps the reading it was followed with (``_fuller``).
    """
    if not track["readings"]:
        return
    side = {"right": 1.0, "left": -1.0}.get(_side_of(track)[0], 0.0)
    chosen = {k: 1 - model for k, (_, (label, model)) in track["readings"].items() if model >= 0 and label * side < 0}

    def follow(instants) -> dict[int, int | None]:
        found: dict[int, int | None] = {}
        last: dict[str, tuple[np.ndarray, float]] = {}  # per camera, the last settled knuckle line and when
        for k in instants:
            if k in chosen or k not in track["readings"]:
                knuckles = track["readings"][k][0][chosen[k]].knuckles if k in chosen else track["knuckles"].get(k, {})
                last.update({serial: (line, time[k]) for serial, (line, _, label) in knuckles.items() if label * side >= 0})
                continue
            readings = track["readings"][k][0]
            votes = {_keeps_order([reading.knuckles[serial][0] for reading in readings], line, readings[0].knuckles[serial][1])
                     for serial, (line, when) in last.items() if serial in readings[0].knuckles and abs(time[k] - when) <= MAX_BRIDGE_S}
            votes.discard(None)
            found[k] = votes.pop() if len(votes) == 1 else None
            if found[k] is not None:
                last.update({serial: (line, time[k]) for serial, (line, _, _) in readings[found[k]].knuckles.items()})
        return found

    seen = np.flatnonzero(track["seen"])
    forward, backward = follow(seen), follow(seen[::-1])
    for k, (readings, _) in track["readings"].items():
        if np.linalg.norm(_palm_center(readings[0].xyz) - _palm_center(readings[1].xyz)) > ONE_HAND_SPANS * size_m:
            continue
        m = chosen[k] if k in chosen else _one_vote(forward[k], backward[k])
        pick = _common(readings) if m is None else readings[m]
        track["xyz"][k], track["error"][k], track["state"][k], track["occluded"][k] = pick.xyz, pick.error_mm, pick.state, pick.occluded
    track["readings"] = {}


def _side_votes(track: dict) -> tuple[np.ndarray, np.ndarray]:
    """What a track says about its side: the votes of its shape where two cameras saw it (``chirality``), and the detectors' labels.

    The shape is left out at instants where the hand's models numbered the knuckles
    in opposite orders and it is not yet settled which to believe
    (``_Sighting.readings``).
    """
    shaped = track["state"] == TWO_VIEWS
    shaped[list(track["readings"])] = False
    labels = np.array([v for at in track["handed"].values() for v in at])
    some = shaped.any(axis=1)
    return _shape_votes(np.where(shaped[some][..., None], track["xyz"][some], np.nan)), labels


def _side_of(track: dict, votes: tuple[np.ndarray, np.ndarray] | None = None) -> tuple[str, dict]:
    """Left or right from all the evidence a track holds (``_side_votes``, or the ``votes`` given)."""
    shape, labels = _side_votes(track) if votes is None else votes
    side, evidence = decide_side(float(shape.mean()) if len(shape) else 0.0, float(labels.mean()) if len(labels) else 0.0)
    evidence["label_votes"] = len(labels)
    return side, evidence


def _join_fragments(pieces: list[dict], time: np.ndarray, size_m: float, volume_m3: float) -> list[dict]:
    """Join the pieces of a hand that was lost and found again (``_follow``) into one track per hand.

    First, one hand found twice for a while, at the same time and in the same place,
    is kept once (``_without_doubles``). Then the pieces seen for at least as long as
    a detector's flash (NOISE_S, from first instant to last) are joined where it is
    clear which hand they continue (``_link_plainly``). The shorter pieces carry too
    little information about a hand's position to compete with the others. Each is
    assigned where it plainly belongs, if anywhere (``_place_short``). The rest are
    joined in the same way as the longer pieces, where their positions are more
    likely a hand's than nothing. ``volume_m3`` is the space the recording's hands
    were seen in (``_space_of``).

    Each returned track holds what its pieces hold, plus ``unbridged`` (T,). It is
    True at the first instant of a piece when the gap before that piece must not be
    bridged (``_place_short``, ``_finish_track``).
    """
    pieces = _without_doubles(pieces, time, size_m)
    first = np.array([np.flatnonzero(p["seen"])[0] for p in pieces], dtype=int)
    last = np.array([np.flatnonzero(p["seen"])[-1] for p in pieces], dtype=int)
    chains = _Chains(pieces, first, last, _apart_at_once(pieces, first, last, time, size_m), time, size_m)
    likely = _handover_likelihood(pieces, first, last, time, size_m)
    lasted = time[last] - time[first]
    nowhere = -np.log(volume_m3)
    _link_plainly(chains, likely, lasted >= NOISE_S, lasted, nowhere)
    _place_short(chains, likely, lasted < NOISE_S, nowhere)
    _link_plainly(chains, likely, np.ones(len(pieces), dtype=bool), lasted, nowhere)
    hands = []
    for group in chains.members.values():
        hand = pieces[group[0]]
        for p in group[1:]:
            _merge_into(hand, pieces[p])
        hand["unbridged"] = np.isin(np.arange(len(time)), first[[p for p in group if p in chains.unbridged]])
        hands.append(hand)
    return hands


class _Chains:
    """The pieces of track joined into hands so far: which chain each piece is in, and what each chain says about its hand.

    A chain is identified by its first piece (``head``) and holds its pieces in the
    order they begin (``members``). Each piece begins and ends after the one before
    it, and the last is the chain's ``tail``. ``unbridged`` holds the pieces whose
    preceding gap must not be bridged (see ``_join_fragments``).
    """

    def __init__(self, pieces: list[dict], first: np.ndarray, last: np.ndarray, apart: np.ndarray, time: np.ndarray, size_m: float):
        n = len(pieces)
        self.first, self.last, self.time = first, last, time
        # Per piece: its palm center where it begins and where it ends, and its span (``_span_of``).
        self.begins = np.array([_palm_center(p["xyz"][k]) for p, k in zip(pieces, first)]).reshape(n, 3)
        self.ends = np.array([_palm_center(p["xyz"][k]) for p, k in zip(pieces, last)]).reshape(n, 3)
        self.span = np.array([_span_of(p, size_m) for p in pieces])
        self.unbridged: set[int] = set()
        self.head = np.arange(n)
        self.tail = np.arange(n)  # per chain head
        self.is_head = np.ones(n, dtype=bool)
        self.members = {i: [i] for i in range(n)}
        self.votes = {i: _side_votes(p) for i, p in enumerate(pieces)}
        self.spans = {i: p["span"][np.isfinite(p["span"])] for i, p in enumerate(pieces)}
        self.apart = apart.copy()  # between chains, by head: seen at once in two places
        self.side = np.zeros(n)  # per chain head: +1 right, -1 left, 0 where not firm (``_firm_side``)
        self.size = np.array([_size_of(s) for s in self.spans.values()]).reshape(n, 2)  # per chain head: median span, how many
        self.alike = np.ones((n, n), dtype=bool)  # between chains, by head: whether they can be one hand
        for c in range(n):
            self._describe(c)

    def _describe(self, c: int) -> None:
        self.side[c] = {"right": 1.0, "left": -1.0}.get(_firm_side(self.votes[c], self.time), 0.0)
        self.size[c] = _size_of(self.spans[c])
        heads = np.flatnonzero(self.is_head)
        alike = ~self.apart[c, heads] & (self.side[c] * self.side[heads] >= 0) & ~_sizes_differ(self.size[c], self.size[heads])
        self.alike[c, heads] = self.alike[heads, c] = alike

    def can_be_one(self, a: int, others) -> np.ndarray:
        """Whether the chain of piece ``a`` and the chains of ``others`` can be one hand: not seen at once in two places,
        not of a left and a right hand, not plainly of different sizes."""
        return self.alike[self.head[a], self.head[others]]

    def unlike(self, a: int, others) -> np.ndarray:
        """Whether the chain of piece ``a`` and the chains of ``others`` are ruled out as one hand by side or size alone, not by being seen at once in two places."""
        return ~self.alike[self.head[a], self.head[others]] & ~self.apart[self.head[a], self.head[others]]

    def off_the_way(self, a: int, u: int, b: int) -> bool:
        """Whether the chain of piece ``u``, lying in the gap between pieces ``a`` and ``b`` of a hand, lies off that hand's path.

        The path is the straight line from where a ends to where b begins, which is
        how the hand would be drawn across the gap without the chain. The chain is
        off it if its beginning or its end lies farther from that line than the
        hand's span (the smaller of a's and b's, ``_span_of``).
        """
        start, line = self.ends[a], self.begins[b] - self.ends[a]
        for point in (self.begins[u], self.ends[self.tail[self.head[u]]]):
            share = np.clip(np.dot(point - start, line) / np.dot(line, line), 0.0, 1.0) if line.any() else 0.0
            if np.linalg.norm(point - start - share * line) > min(self.span[a], self.span[b]):
                return True
        return False

    def join(self, a: int, b: int) -> int:
        """Join the chains of pieces ``a`` and ``b``. Returns the head of the joined chain."""
        c, d = sorted((self.head[a], self.head[b]), key=lambda h: self.first[h])
        self.members[c] = sorted(self.members[c] + self.members.pop(d), key=lambda p: self.first[p])
        self.head[self.members[c]] = c
        self.tail[c] = self.members[c][-1]
        self.is_head[d] = False
        self.votes[c] = tuple(np.concatenate([x, y]) for x, y in zip(self.votes[c], self.votes.pop(d)))
        self.spans[c] = np.concatenate([self.spans[c], self.spans.pop(d)])
        self.apart[c] |= self.apart[d]
        self.apart[:, c] |= self.apart[:, d]
        self._describe(c)
        return c


def _link_plainly(chains: _Chains, likely: np.ndarray, taking_part: np.ndarray, lasted: np.ndarray, nowhere: float) -> None:
    """Join the pieces selected by ``taking_part`` into hands where it is clear which piece continues which (see ``_join_fragments``).

    A hand-over runs from the end of one piece to the beginning of a later one. It
    is possible only if the two can be one hand (``_Chains.can_be_one``) and a hand
    could have moved from the one place to the other in the time between. The most
    likely hand-overs are made first (``_handover_likelihood``). Each is made only if
    it is clearly more likely than every other hand-over still open to either of its
    two pieces. A piece that could equally continue one hand or another, or be
    continued by one piece or another, is not joined there.

    A side counts only if it is based on more than a moment's evidence
    (``_firm_side``), so a piece the detector labeled as the other hand for a moment
    can still join the hand its position indicates. A hand-over is also not made
    across a hand joined so far that lies wholly between its two pieces and could be
    the same hand as both. A hand is not in two places at once, and the one in
    between is more likely that same hand than another one.

    ``lasted`` is how long each piece was seen, from first instant to last, and
    ``nowhere`` is the likelihood of a piece's position if it is no hand
    (``_place_short``). One hand reconstructed a second time, a little apart, lasts
    one or a few frames (see ``_apart_at_once``), as does a false detection between
    detector misses. So a piece seen for less time than a bridged gap (MAX_BRIDGE_S)
    counts as a rival to a hand-over only if it would be found within a bridged gap
    of the other piece.

    A piece seen for less time than a detector's flash (NOISE_S) may be no hand at
    all. It is joined only if one of two things holds. Either it is found within a
    bridged gap of the other piece, or some piece can follow it in the same hand and
    its position is more likely a point on the hand's path to that piece than no hand
    at all. A later piece is left out of the rivals of a hand-over to the short piece
    only if the short piece passes that second test for it. Both tests use the piece
    at the end of the hand joined so far, not the whole hand. A hand-over runs from
    or to that piece's position, which carries no more information than that piece
    does, however long the hand was tracked before.
    """
    first, last, head = chains.first, chains.last, chains.head
    short, brief = lasted < NOISE_S, lasted < MAX_BRIDGE_S
    reachable = np.isfinite(likely) & taking_part[:, None] & taking_part[None]
    candidates = sorted(zip(*np.nonzero(reachable)), key=lambda pair: -likely[pair])

    def on_the_way(a, b, c) -> np.ndarray:
        """Whether b's position is more likely a point on the hand's path from a to c than no hand at all."""
        with np.errstate(invalid="ignore"):
            return reachable[a, c] & (likely[a, b] + likely[b, c] - likely[a, c] > nowhere)

    def soon(a, b) -> np.ndarray:
        """Whether b begins within a bridged gap of a's end."""
        return chains.time[first[b]] - chains.time[last[a]] <= MAX_BRIDGE_S

    made = True
    while made:
        made = False
        heads = np.flatnonzero(chains.is_head & taking_part)
        tails = chains.tail[heads]
        for i, j in candidates:
            # Only the last piece of a chain hands over, and only to the first piece of another.
            if not chains.is_head[j] or chains.tail[head[i]] != i or head[i] == j or not chains.can_be_one(i, j):
                continue
            # Skip if a hand lies wholly between i and j and could be the same hand as both, unless that hand plainly
            # belongs in a gap of a hand of another side or size (``_held_by_unlike``).
            inside = (first[heads] > last[i]) & (last[tails] < first[j]) & reachable[i, heads] & reachable[tails, j] \
                & chains.can_be_one(i, heads) & chains.can_be_one(j, heads)
            if any(not _held_by_unlike(chains, likely, h, max(likely[i, h], likely[t, j]) + np.log(PLAIN_RATIO))
                   for h, t in zip(heads[inside], tails[inside])):
                continue
            # Pieces that could come after j, or before i, in the same hand.
            after = (first[heads] > last[j]) & reachable[j, heads] & chains.can_be_one(j, heads)
            before = (last[tails] < first[i]) & reachable[tails, i] & chains.can_be_one(i, tails)
            if short[j]:
                after &= on_the_way(i, j, heads)
            if short[i]:
                before &= on_the_way(tails, i, j)
            if (short[j] and not (soon(i, j) or after.any())) or (short[i] and not (soon(i, j) or before.any())):
                continue
            # Rivals: other pieces that i could hand over to, except those that could come after j in the same hand,
            # and other pieces that could hand over to j, except those that could come before i in the same hand.
            to = heads[(heads != j) & (head[heads] != head[i]) & reachable[i, heads] & chains.can_be_one(i, heads) & ~after
                       & (~brief[heads] | soon(i, heads))]
            frm = tails[(tails != i) & (head[tails] != head[j]) & reachable[tails, j] & chains.can_be_one(j, tails) & ~before
                        & (~brief[tails] | soon(tails, j))]
            if np.all(likely[i, j] > np.concatenate([likely[i, to], likely[frm, j]]) + np.log(PLAIN_RATIO)) and \
                    not any(_held_by_unlike(chains, likely, p, likely[i, j] + np.log(PLAIN_RATIO)) for p in (i, j)):
                chains.join(i, j)
                heads = np.flatnonzero(chains.is_head & taking_part)
                tails = chains.tail[heads]
                made = True


def _held_by_unlike(chains: _Chains, likely: np.ndarray, p: int, above: float) -> bool:
    """Whether the chain of piece ``p`` sits in a brief gap of a hand that is ruled out as the same hand only by side or size, and fits that hand's path with a likelihood greater than ``above``.

    A brief gap means that the other hand was seen within a bridged gap
    (MAX_BRIDGE_S) before the chain began, or was still seen as it began, and was
    seen again within a bridged gap after the chain ended, or already before it
    ended. A piece that fits there clearly better than anything it would otherwise be
    joined to is that hand with its side or size mistaken, so it is not joined to
    another hand. A detector can name the wrong side for up to a second at a time:
    mediapipe did so for 58 frames (0.97 s) on the right hand of a demo recording.
    The likelihood of the piece being on that hand's path is computed as in
    ``_place_short``.
    """
    first, last, time = chains.first, chains.last, chains.time
    start = chains.head[p]
    end = chains.tail[start]
    for c, group in chains.members.items():
        if c == start or not chains.unlike(p, c):
            continue
        for a, b in zip(group[:-1], group[1:]):
            if time[first[start]] - time[last[a]] <= MAX_BRIDGE_S and time[first[b]] - time[last[end]] <= MAX_BRIDGE_S \
                    and likely[a, start] + likely[end, b] - likely[a, b] > above:
                return True
    return False


def _place_short(chains: _Chains, likely: np.ndarray, short: np.ndarray, nowhere: float) -> None:
    """Assign each piece too short to compete with the others (``_join_fragments``) where it plainly belongs, if anywhere.

    Such a piece can be a moment of a hand that was otherwise tracked in other pieces,
    a detector's flash, or another hand found for a moment. Each slot it could fill
    is scored by how likely the piece's position is there, as a density in space
    (``_likelihood``):

    * in the gap between two pieces a and b of a hand: the likelihood that a hand
      found at a and again at b passes through the piece's position at the time it
      was seen (the likelihood of the hand-overs from a to it and from it to b,
      divided by that of the hand-over from a to b);
    * after a hand's last piece or before its first: the likelihood of the hand-over
      to it or from it.

    The piece goes to the most likely slot if two conditions hold. First, that slot
    is clearly more likely (PLAIN_RATIO) than every slot it could take in another
    hand, not counting short pieces that lie in the same gap and can go there too.
    Second, either the piece is found within a bridged gap (MAX_BRIDGE_S) of a piece
    of the hand, across which the hand would otherwise be interpolated, or it lies
    in a gap of the hand where its position is more likely than the piece being no
    hand at all. That last likelihood is ``nowhere``: the likelihood of anything
    found anywhere in the space the recording's hands were seen in (``_space_of``).
    Short pieces combined this way can then join a hand together.

    Being found soon shows that a piece can be the hand, not that its position is the
    hand's. A fast move and a flash beside a hand that was just lost look alike. The
    hand's path across the gap is taken to be the straight line from where it was
    lost to where it was found again. If the piece lies on that line, the path drawn
    through it is about the same as the path drawn without it. A flash lies off that
    line, and so does a depth reading of the hand taken on something else. The hand
    itself may also lie off it, if it went out or up and came back, but a path drawn
    through the piece would then show a move that may not have been made. So when a
    piece is put into a gap of a hand only because it was found within a bridged gap
    of it, and it lies off the hand's path (``_Chains.off_the_way``), the gaps on
    either side of it are not bridged (``_Chains.unbridged``).
    """
    first, last, time = chains.first, chains.last, chains.time
    changed = True
    while changed:
        changed = False
        movable = {h for h in chains.members if all(short[p] for p in chains.members[h])}
        for u in sorted(movable, key=lambda h: first[h]):
            if not chains.is_head[u]:
                continue
            tail = chains.tail[u]
            places = []  # (likelihood, chain, the gap of that chain it lies in: its pieces before and after)
            for c, group in chains.members.items():
                if c == u or not chains.can_be_one(u, c):
                    continue
                if np.isfinite(likely[group[-1], u]):
                    places.append((likely[group[-1], u], c, (group[-1], None)))
                if np.isfinite(likely[tail, c]):
                    places.append((likely[tail, c], c, (None, c)))
                for a, b in zip(group[:-1], group[1:]):
                    if last[a] < first[u] and last[tail] < first[b] and np.isfinite(likely[a, u] + likely[tail, b]):
                        places.append((likely[a, u] + likely[tail, b] - likely[a, b], c, (a, b)))
            if not places:
                continue
            best, c, (a, b) = max(places, key=lambda place: place[0])

            def together(other: int) -> bool:
                # Another short piece in the same gap can go there too, so it is not a rival.
                return other in movable and (a is None or last[a] < first[other]) and (b is None or last[chains.tail[other]] < first[b])

            rivals = [likelihood for likelihood, other, _ in places if other != c and not together(other)]
            near = (a is not None and time[first[u]] - time[last[a]] <= MAX_BRIDGE_S) or \
                (b is not None and time[first[b]] - time[last[tail]] <= MAX_BRIDGE_S)
            in_gap = a is not None and b is not None and best > nowhere
            if (near or in_gap) and all(best > rival + np.log(PLAIN_RATIO) for rival in rivals):
                if a is not None and b is not None and not in_gap and chains.off_the_way(a, u, b):
                    chains.unbridged.update((u, b))
                chains.join(c, u)
                changed = True


def _cut_where_doubtful(pieces: list[dict], time: np.ndarray, size_m: float) -> list[dict]:
    """Split a piece at each step where it may have switched from one hand to another.

    A piece is followed from one instant to the next where a camera followed the
    hand in its pictures and nothing else was about as near. But a camera's track can
    itself switch to another hand, found at the same instant the camera lost the one
    it followed (or to a false detection, and back). The hand it lost is then usually
    found again a moment later, near where it was, as a piece of its own. Or the
    piece it switched to was lost a moment before.

    So each step of a piece is checked against every other piece that begins soon
    after the step or ends soon before it. "Soon" is within a bridged gap
    (MAX_BRIDGE_S) plus two instants, one for the instant lost on the timeline at
    each end of a detector's gap. The piece is split at the step if either of these
    holds:

    * the other piece is plainly the more likely continuation across the step
      (``_likelihood``, PLAIN_RATIO). The step itself is scored by the better of two
      predictions: that the hand stayed where it was, or that it kept heading the way
      it was moving;
    * the detectors name one side before the step and the other after it, and the
      other piece does not contradict the side it would continue.

    Which piece continues which is then left to ``_join_fragments``, which knows
    everything that came after.
    """
    step = float(np.median(np.diff(time)))
    window = round(MAX_BRIDGE_S / step) + 2
    speeds = _speeds(pieces, time)
    if not len(speeds):
        return pieces
    speed = float(speeds.mean())
    seen = [np.flatnonzero(p["seen"]) for p in pieces]
    centers = [_palm_center(p["xyz"]) for p in pieces]
    errors = [np.array([_palm_error_m(e) if s else np.nan for e, s in zip(p["error"], p["seen"])]) for p in pieces]

    def side(piece: dict, instants) -> float:
        """The side the detectors name at the given instants: +1 right, -1 left, 0 neither plainly."""
        labels = [v for k in instants for v in piece["handed"].get(k, [])]
        return float(np.sign(np.mean(labels))) if labels and abs(np.mean(labels)) >= CLEAR_SIDE else 0.0

    cuts: list[dict[int, float]] = [{} for _ in pieces]  # per piece, the steps to split at and how likely each was
    for a, at in enumerate(seen):
        for c, other in enumerate(seen):
            if c == a:
                continue
            # Forward: c begins just after a step of a. Backward: c ends just before it. ``edge`` is that end of c,
            # ``kept`` is the end of the step that c would continue, and ``moved_to`` is the step's other end. ``far``
            # is the instant of piece a ``window`` instants beyond ``kept``, from which a was heading toward ``kept``.
            for forward, edge in ((True, other[0]), (False, other[-1])):
                steps = range(max(edge - window + 1, at[0] + 1), min(edge, at[-1]) + 1) if forward else \
                    range(max(edge + 1, at[0] + 1), min(edge + window, at[-1]) + 1)
                for k in steps:
                    kept, moved_to = (k - 1, k) if forward else (k, k - 1)
                    far = max(at[0], k - 1 - window) if forward else min(at[-1], k + window)
                    elapsed = abs(float(time[edge] - time[kept]))
                    found = np.linalg.norm(centers[c][edge] - centers[a][kept])
                    if not np.isfinite(_link(found, size_m, elapsed, errors[a][kept], errors[c][edge])[0]):
                        continue
                    heading = (centers[a][kept] - centers[a][far]) / max(abs(float(time[kept] - time[far])), step)
                    moved = centers[a][moved_to] - centers[a][kept]
                    link = _likelihood(min(np.linalg.norm(moved), np.linalg.norm(moved - heading * step)), step,
                                       np.hypot(errors[a][kept], errors[a][moved_to]), speed)
                    near_kept, near_moved = (range(far, k), range(k, k + window)) if forward else (range(k, far + 1), range(k - window, k))
                    near_edge = range(edge, edge + window) if forward else range(edge - window + 1, edge + 1)
                    was, became = side(pieces[a], near_kept), side(pieces[a], near_moved)
                    sides_change = was * became < 0 and was * side(pieces[c], near_edge) >= 0
                    plainly = _likelihood(found, elapsed, np.hypot(errors[a][kept], errors[c][edge]), speed) > link + np.log(PLAIN_RATIO)
                    if (plainly or sides_change) and link < cuts[a].get(k, np.inf):
                        cuts[a][k] = link
    # Where several doubtful steps fall less than ``window`` instants apart, keep only the least likely.
    for at in cuts:
        for k in sorted(at, key=at.get):
            if k in at:
                for other in [o for o in at if o != k and abs(o - k) < window]:
                    del at[other]
    return [part for piece, at in zip(pieces, cuts) for part in _split_at(piece, at, time)]


def _split_at(piece: dict, instants, time: np.ndarray) -> list[dict]:
    """Cut a piece into parts. Each part begins at one of the given instants (timeline indices) or at the piece's beginning."""
    parts = []
    for k in sorted(instants, reverse=True):
        later = {key: piece[key].copy() for key in _ARRAYS}
        later.update({key: {i: v for i, v in piece[key].items() if i >= k} for key in _ENTRIES})
        _forget(later, np.arange(len(time)) < k)
        _forget(piece, np.arange(len(time)) >= k)
        parts.append(later)
    return parts + [piece]


def _without_strays(pieces: list[dict], time: np.ndarray, size_m: float) -> list[dict]:
    """Drop the first or last instant of a piece if the hand found there lies much farther from the rest of the piece than the rest then moves.

    The instant is dropped if its distance from the neighboring instant exceeds the
    distance the rest of the piece moves from that neighbor in a bridged gap's time
    (MAX_BRIDGE_S) by more than two hands can be apart (ONE_HAND_SPANS). A hand does
    not stop dead from such a speed, nor start at it from rest, so nothing ties the
    instant to this piece or to any other. It may be another hand or something else
    that a camera's track switched to as it ended or began, or a depth reading off
    the hand. Nothing says which.
    """
    lag = max(1, round(MAX_BRIDGE_S / float(np.median(np.diff(time)))))
    for piece in pieces:
        at = np.flatnonzero(piece["seen"])
        center = _palm_center(piece["xyz"][at])
        if len(at) >= 3:
            reach = min(lag, len(at) - 2)
            for end, rest, later in ((0, 1, 1 + reach), (-1, -2, -2 - reach)):
                if np.linalg.norm(center[end] - center[rest]) - np.linalg.norm(center[later] - center[rest]) > ONE_HAND_SPANS * size_m:
                    _forget(piece, np.arange(len(time)) == at[end])
    return pieces


def _merge_into(home: dict, piece: dict) -> None:
    """Copy a piece of a hand into that hand's track. Where both have the hand at an instant, the piece replaces the track's own only if it has more joints seen by two cameras."""
    seen = piece["seen"] & ~(home["seen"] & ((piece["state"] == TWO_VIEWS).sum(axis=1) <= (home["state"] == TWO_VIEWS).sum(axis=1)))
    for key in _ARRAYS:
        home[key][seen] = piece[key][seen]
    for k in np.flatnonzero(seen):
        for key in _ENTRIES:
            home[key].pop(k, None)
            if k in piece[key]:
                home[key][k] = piece[key][k]


def _apart_at_once(pieces: list[dict], first: np.ndarray, last: np.ndarray, time: np.ndarray, size_m: float) -> np.ndarray:
    """(n, n) True for two pieces seen at once in two places, which are two hands.

    One hand is sometimes reconstructed twice at the same instant, when the two
    models disagree about it and their answers are not recognized as one hand (at
    the edge of the picture, or half hidden). In the demo recordings such a repeat
    lay 0.9 of the hand's span from the hand (7.1 cm, span 8.1 cm), and repeats last
    one or a few frames. So two pieces count as two hands only if they are seen at
    once, farther apart than the hand's span (the smaller of the two pieces',
    ``_span_of``), for longer than a gap that would be bridged.
    """
    step = float(np.median(np.diff(time)))
    span = np.array([_span_of(p, size_m) for p in pieces])
    apart = np.zeros((len(pieces), len(pieces)), dtype=bool)
    for a in range(len(pieces)):
        for b in np.flatnonzero((first <= last[a]) & (last >= first[a])):
            if b > a:
                during = slice(max(first[a], first[b]), min(last[a], last[b]) + 1)
                distance = np.linalg.norm(_palm_center(pieces[a]["xyz"][during]) - _palm_center(pieces[b]["xyz"][during]), axis=-1)
                apart[a, b] = apart[b, a] = (distance > min(span[a], span[b])).sum() * step > MAX_BRIDGE_S
    return apart


def _span_of(piece: dict, size_m: float) -> float:
    """The span of a piece's hand, meters: the median of its spans measured by two cameras (``_measured_span``), capped at the span of the recording's hands (``size_m``). It is ``size_m`` where none was measured."""
    with missing_is_fine():
        return float(np.nanmin([size_m, np.nanmedian(piece["span"][piece["seen"]])]))


def _without_doubles(pieces: list[dict], time: np.ndarray, size_m: float) -> list[dict]:
    """Merge each piece that is one hand found twice into the longer piece that also holds that hand.

    A piece is merged if at least half of its instants are also instants of a piece
    with at least as many instants, and its median distance from that piece, over the
    instants both are seen, is within the hand's span. The span is the smaller of the
    two pieces' own (``_span_of``). Among several such pieces, the nearest by that
    median distance is chosen. Two pieces whose sides contradict each other
    (``_firm_side``) are never merged.
    """
    seen = [np.flatnonzero(p["seen"]) for p in pieces]
    span = [_span_of(p, size_m) for p in pieces]
    side = [_firm_side(_side_votes(p), time) for p in pieces]
    kept = np.ones(len(pieces), dtype=bool)
    for b in np.argsort([len(at) for at in seen], kind="stable"):
        nearest = None
        for a in np.flatnonzero(kept):
            if a == b or len(seen[a]) < len(seen[b]) or seen[a][0] > seen[b][-1] or seen[a][-1] < seen[b][0]:
                continue
            both = np.intersect1d(seen[a], seen[b])
            if 2 * len(both) < len(seen[b]):
                continue
            if {side[a], side[b]} == {"left", "right"}:
                continue
            apart = float(np.median(np.linalg.norm(_palm_center(pieces[a]["xyz"][both]) - _palm_center(pieces[b]["xyz"][both]), axis=-1)))
            if apart <= min(span[a], span[b]) and (nearest is None or apart < nearest[1]):
                nearest = (a, apart)
        if nearest is not None:
            _merge_into(pieces[nearest[0]], pieces[b])
            side[nearest[0]] = _firm_side(_side_votes(pieces[nearest[0]]), time)
            kept[b] = False
    return [p for p, keep in zip(pieces, kept) if keep]


def _firm_side(votes: tuple[np.ndarray, np.ndarray], time: np.ndarray) -> str | None:
    """The side that the votes (``_side_votes``) name, if there are at least as many votes as a bridged gap (MAX_BRIDGE_S) has instants; None otherwise.

    A detector can mistake a hand for the other hand for a moment, so a side named by
    fewer votes does not count against a position that says otherwise.
    """
    moment = round(MAX_BRIDGE_S / float(np.median(np.diff(time)))) + 1
    return _side_of({}, votes)[0] if sum(len(v) for v in votes) >= moment else None


def _speeds(pieces: list[dict], time: np.ndarray) -> np.ndarray:
    """How fast the hands of this recording moved where they were followed, meters per second, at every instant of every piece.

    Each speed is measured over the longest gap that is bridged (MAX_BRIDGE_S), so
    that jitter of the reconstruction from one instant to the next matters less. If
    no piece lasted that long, it is measured over the longest time any piece did.
    Empty if no piece was seen at two instants.
    """
    step = float(np.median(np.diff(time)))
    longest = max((int(p["seen"].sum()) for p in pieces), default=0)
    lag = min(max(1, round(MAX_BRIDGE_S / step)), longest - 1)
    if lag < 1:
        return np.zeros(0)
    speeds = [np.zeros(0)]
    for piece in pieces:
        center = _palm_center(piece["xyz"][piece["seen"]])
        speeds.append(np.linalg.norm(center[lag:] - center[:-lag], axis=-1) / (lag * step))
    speeds = np.concatenate(speeds)
    return speeds[np.isfinite(speeds)]


def _handover_likelihood(pieces: list[dict], first: np.ndarray, last: np.ndarray, time: np.ndarray, size_m: float) -> np.ndarray:
    """(n, n) How likely each hand-over from the end of piece i to the beginning of piece j is (``_likelihood``).

    -inf where i cannot hand over to j. That is where j does not begin and end after
    i, or where no hand could have moved from i's last place to j's first in the time
    between (``_link``). If j begins while i is still seen, the hand-over is taken at
    j's first instant. It is allowed only if, at every instant both are seen, they
    are no farther apart than one hand found twice can be (the smaller of the two
    pieces' spans, ``_span_of``, as in ``_apart_at_once``).
    """
    n = len(pieces)
    span = np.array([_span_of(p, size_m) for p in pieces])
    speeds = _speeds(pieces, time)
    speed = float(speeds.mean()) if len(speeds) else 0.0
    step = float(np.median(np.diff(time)))
    likely = np.full((n, n), -np.inf)
    later = (first[None] > first[:, None]) & (last[None] > last[:, None])
    # Where j begins after i has ended, from i's last place to j's first.
    start = np.array([_palm_center(p["xyz"][k]) for p, k in zip(pieces, first)]).reshape(n, 3)
    end = np.array([_palm_center(p["xyz"][k]) for p, k in zip(pieces, last)]).reshape(n, 3)
    start_error = np.array([_palm_error_m(p["error"][k]) for p, k in zip(pieces, first)])
    end_error = np.array([_palm_error_m(p["error"][k]) for p, k in zip(pieces, last)])
    i, j = np.nonzero(later & (first[None] > last[:, None]))
    elapsed = np.maximum(time[first[j]] - time[last[i]], step)
    distance, _ = _link(np.linalg.norm(start[j] - end[i], axis=-1), size_m, elapsed, end_error[i], start_error[j])
    reach = np.isfinite(distance)
    likely[i[reach], j[reach]] = _likelihood(distance[reach], elapsed[reach], np.hypot(end_error[i], start_error[j])[reach], speed)
    # Where j begins while i is still seen.
    for i, j in zip(*np.nonzero(later & (first[None] <= last[:, None]))):
        both = slice(first[j], last[i] + 1)
        with missing_is_fine():
            apart = np.linalg.norm(_palm_center(pieces[i]["xyz"][both]) - _palm_center(pieces[j]["xyz"][both]), axis=-1)
        if np.nanmax(apart, initial=0.0) > min(span[i], span[j]):
            continue
        errors = _palm_error_m(pieces[i]["error"][first[j]]), _palm_error_m(pieces[j]["error"][first[j]])
        distance, _ = _link(np.linalg.norm(_palm_center(pieces[j]["xyz"][first[j]]) - _palm_center(pieces[i]["xyz"][first[j]])), size_m, step, *errors)
        if np.isfinite(distance):
            likely[i, j] = _likelihood(float(distance), step, float(np.hypot(*errors)), speed)
    return likely


# The integral over all of space of exp(-d / s) / (s (d^2 + s^2)), the same for every
# s: 4 pi times the integral of u^2 exp(-u) / (1 + u^2) over u from 0 to infinity.
_LIKELIHOOD_TOTAL = 4.0 * np.pi * quad(lambda u: u * u * np.exp(-u) / (1.0 + u * u), 0.0, np.inf)[0]


def _likelihood(distance: float, elapsed: float, error: float, speed: float) -> float:
    """How likely one hand is to be found ``distance`` from where it was ``elapsed`` seconds before: the log of a density in space, per cubic meter.

    The distance a hand covers in that time is assumed to scale with the average
    speed of the hands in this recording (``speed``, the mean of ``_speeds``), plus
    the combined stated error of the two places (``error``): s = speed * elapsed +
    error. The density is exp(-d / s) / (s (d^2 + s^2)) for a distance d, divided by
    its integral over space, which is the same for every s.

    A place much farther away than s would need a speed well above that of this
    recording's hands, so it is unlikely. A place within about s of where the hand
    was lost is likely, and more so the smaller s is, that is, the sooner the hand
    was found. Long after the hand was lost it could have gone anywhere, so being
    near where it was lost says little.
    """
    scale = speed * elapsed + error
    return -distance / scale - np.log(scale) - np.log(distance**2 + scale**2) - np.log(_LIKELIHOOD_TOTAL)


def _size_of(spans: np.ndarray) -> tuple[float, int]:
    """The median of a hand's spans measured by two cameras (``_store``), and how many there are; NaN and 0 without any."""
    return (float(np.median(spans)), len(spans)) if len(spans) else (np.nan, 0)


def _sizes_differ(size_a: np.ndarray, sizes_b: np.ndarray) -> np.ndarray:
    """Whether two hands (or one and each of several) are plainly of different sizes, from their (median span, count) (``_size_of``).

    The ratio of their medians must exceed the largest ratio seen between two medians
    of one hand, each over as many measurements as the smaller of the two counts
    (SIZE_RATIOS).
    """
    sizes_b = np.asarray(sizes_b, dtype=float).reshape(-1, 2)
    counts, ratios = zip(*SIZE_RATIOS)
    fewer = np.minimum(size_a[1], sizes_b[:, 1])
    allowed = np.where(fewer >= counts[0], np.interp(fewer, counts, ratios), np.inf)
    with np.errstate(invalid="ignore"):
        ratio = np.maximum(size_a[0], sizes_b[:, 0]) / np.minimum(size_a[0], sizes_b[:, 0])
    return ratio > allowed


def _finish_track(track: dict, time: np.ndarray) -> Hand3D | None:
    """Bridge short gaps, drop noise tracks, decide left or right, and measure the hand's size.

    A gap is not bridged into an instant marked ``unbridged`` (``_join_fragments``).
    """
    state, xyz, error = track["state"], track["xyz"], track["error"]
    seen = (state != MISSING).any(axis=1)
    # A "hand" seen for less than half a second in total is a false detection.
    if seen.sum() * float(np.median(np.diff(time))) < 0.5:
        return None

    for j in range(21):
        known = state[:, j] != MISSING
        if known.sum() < 2:
            continue
        idx = np.nonzero(known)[0]
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a > 1 and (time[b] - time[a]) <= MAX_BRIDGE_S and not track["unbridged"][a + 1:b + 1].any():
                frac = ((time[a + 1:b] - time[a]) / (time[b] - time[a]))[:, None]
                xyz[a + 1:b, j] = xyz[a, j] * (1 - frac) + xyz[b, j] * frac
                # An interpolated point is no better than the worse of its two ends.
                error[a + 1:b, j] = max(error[a, j], error[b, j])
                state[a + 1:b, j] = INTERPOLATED

    side, evidence = _side_of(track)
    spans = track["span"][np.isfinite(track["span"])]
    return Hand3D(side=side, side_evidence=evidence, xyz=xyz, error_mm=error, state=state, occluded=track["occluded"],
                  size_m=float(np.median(spans)) if len(spans) else np.nan, size_samples=len(spans))
