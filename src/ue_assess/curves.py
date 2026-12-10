"""The curves of the timeline, and the range of motion read from them.

The measures summarize a test in a few numbers. The timeline shows what those
numbers were taken from, sample by sample: how fast the wrist and each fingertip
moved, how high the hand was, how far the fingers were opened, and the angle of
each joint. This module builds those series for the tested hand, all on one
regular timeline (``measures.CURVE_HZ`` samples per second, starting with the
skeleton), and reads the range of motion of each joint off its series.

Every series is built the same way as in the measures. A sample counts as not seen
when a point it needs was not located or was located too uncertainly. Gaps short
enough for the skeleton to bridge are bridged, each continuous stretch is low-pass
filtered, and nothing is carried across a longer gap. A series is NaN where it has
no value. Each series has a status and reasons like any other value in the app,
judged over the analyzed time (the timed part of the test).

The definition of each angle, and how far it can be trusted in principle, is in
``ue_assess.rom``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ue_assess import measures, rom
from ue_assess.measures import ANALYSIS_HZ, CURVE_HZ, CUTOFF_HZ, DECIMALS, Followed, Trust
from ue_assess.model import ESTIMATED, ESTIMATED_SHARE, MEASURED_SHARE, UNAVAILABLE, UNRELIABLE, Measure, Value
from ue_assess.numeric import missing_is_fine
from ue_assess.pose.fuse import TWO_VIEWS, Hand3D, Skeleton3D
from ue_assess.pose.hand_models import FINGERTIPS, INDEX_TIP, LITTLE_TIP, THUMB_TIP

GROUP_ROM = "Range of motion"
FINGER_NAMES = ("thumb", "index", "middle", "ring", "little")
FILTERED = f" Taken from positions passed through a {CUTOFF_HZ:.0f} Hz low-pass filter."
# Key, label, unit, group and definition of every series but the joint angles, in the
# order the app lists them. The definitions name the wrist; the reasons of a series
# say when the center of the palm was followed instead.
SERIES = (
    ("wrist_speed", "Wrist speed", "m/s", "Speed", "How fast the wrist moves, in any direction." + FILTERED),
    *((f"tip_speed_{name}", f"{'Thumb' if name == 'thumb' else name.capitalize() + ' finger'} tip speed", "m/s", "Speed",
       f"How fast the tip of the {'thumb' if name == 'thumb' else name + ' finger'} moves, in any direction. It adds the finger's own"
       " movement to that of the hand." + FILTERED) for name in FINGER_NAMES),
    ("acceleration", "Wrist acceleration", "m/s²", "Speed",
     "How fast the wrist's velocity changes, in size or in direction: high where the hand speeds up, brakes or turns." + FILTERED),
    ("jerk", "Wrist jerk", "m/s³", "Speed",
     "How fast the wrist's acceleration changes. A movement made in one go has a low, even jerk; corrections on the way show as"
     " peaks. Tracking jitter shows in it far more than in speed, so compare its peaks with the video before reading them as"
     " the hand's own." + FILTERED),
    ("height", "Wrist height above the table", "cm", "Path", "How high the wrist is above the table top." + FILTERED),
    ("out_of_plane", "Out-of-plane deviation", "cm", "Path",
     "During each movement that was measured, how far the wrist is from the flat plane that fits the path of that movement best."
     " A movement that stays in one plane, as a straight line or a single arc does, stays at 0. There is no value between"
     " movements." + FILTERED),
    ("opening", "Thumb-to-index opening", "mm", "Hand shape",
     "Distance between the tips of thumb and index finger, read only where both cameras located both fingertips, and passed"
     f" through a {CUTOFF_HZ:.0f} Hz low-pass filter."),
    ("finger_spread", "Finger spread (index tip to little-finger tip)", "mm", "Hand shape",
     "Distance between the tips of the index finger and the little finger, read only where both cameras located both fingertips,"
     f" and passed through a {CUTOFF_HZ:.0f} Hz low-pass filter."),
)
ANGLE_FILTERED = f" The angle is passed through a {CUTOFF_HZ:.0f} Hz low-pass filter."
# The lowest and highest value of a joint over the analyzed time are these percentiles
# of its series, so that a few samples with a tracking error do not set the range.
# In a 20 s test they leave out 0.4 s at either end.
LOW_PERCENTILE, HIGH_PERCENTILE = 2, 98
# No hand joint reaches these angles, so a sample beyond them is a tracking error
# and counts as not seen. The limits are far outside what any hand can do (a finger
# joint bent back by more than 60 degrees, or folded by more than 150); they are not
# the range of a healthy hand.
BENDS_BETWEEN_DEG = (-60.0, 150.0)
# A sample of an angle that differs by more than this from the median of the samples
# within SPIKE_WINDOW_S of it is a spike: the hand model briefly misplaced a joint.
# A joint that moves steadily, however fast, stays at the median of its own
# neighborhood and is never flagged.
SPIKE_DEG = 20.0
SPIKE_WINDOW_S = 0.1
# The forearm is located this many times per second, or at the skeleton's sample
# rate if that is lower.
FOREARM_HZ = 30.0
# The angles that turn with the whole palm. The palm's points are 6 to 10 cm apart,
# so one camera's depth sensor places them well enough for an angle. Finger bones
# are 2 to 4 cm long, so the other angles are read only where two cameras located
# their points. In a one-camera recording they are still read, and marked unreliable.
OF_THE_PALM = ("wrist_flexion", "wrist_deviation", "palm_turn")

ROM_NOTES = (
    "Joint angles are worked out from the joint positions the hand models found in the pictures, not measured on the hand."
    " Expect errors of several degrees, more while a finger is hidden from a camera. They are not goniometer measurements; use"
    " them to follow one patient from recording to recording.",
    f"Lowest and highest are the {LOW_PERCENTILE}nd and {HIGH_PERCENTILE}th percentile of the angle over the timed part of the test, so"
    " that a few samples in which tracking slipped do not set them; the range is their difference, and typical is the median.",
    "The wrist's angles are estimates: the forearm's direction is fitted to the surface of the arm (skin or sleeve) that the depth"
    " cameras see behind the wrist, and can be off by ten degrees or more.",
    "The range is the motion the hand used in this test, not the most the joint can do.",
)
ONE_CAMERA_FINGERS = ("The hand was located by one camera only in this recording. One camera places a finger joint along its line of sight by"
                      " depth alone, which is too coarse for the angle between two finger bones.")
ONE_CAMERA_PALM = ("Most of the time the hand was located by one camera only. One camera alone places the hand less exactly than two do,"
                   " so the angle is less exact.")
HIDDEN = ("Most of the time a joint this is read from was hidden from one of the cameras, behind the hand or the apparatus, and that"
          " camera could only guess where it was.")
NEEDS_SIDE = ("Whether this is a left or a right hand could not be told, and which way a joint bends is read from which face of the"
              " hand is the palm. Choose the hand to get this angle.")
# The side is settled when the clinician set it, or when the hand's shape and the detector's label were both
# available and agreed. Either alone can be wrong (pose.fuse.decide_side): the shape when fingers are held bent
# backward, which makes a hand look like the mirror image of the other, and the label for a hand unlike those the
# model was trained on.
SIDE_FROM_ONE_SIGN = ("Whether this is a left or a right hand rests on one sign only: the hand's shape or the detector's reading of the"
                      " picture, not both. Which way a joint bends is read from which face of the hand is the palm, so if this is the"
                      " other hand, this angle reads the wrong way round. Choose the hand to settle it.")
NO_DEPTH_READ = "The depth images were not read for this result, and the forearm's direction is taken from them."


@dataclass
class Timeline:
    """The series of one recording and what was read from them."""

    described: dict  # result.curves without the movements: where the series are and what each is
    values: np.ndarray  # (samples, series) float32, NaN where a series has no value
    rom: dict  # result.rom
    measures: list[Measure]  # lowest, highest and range of each joint, for the list of measures


def rom_key(joint: str) -> str:
    """The key of a joint's series among the curves."""
    return f"rom_{joint}"


def forearm_instants(time: np.ndarray, hand: Hand3D) -> np.ndarray:
    """The samples of the skeleton's timeline ``time`` at which the forearm of ``hand`` is located: FOREARM_HZ times
    a second, from the first sample with the hand in view to the last."""
    present = np.nonzero(hand.present)[0]
    if len(present) == 0 or len(time) < 2:
        return np.empty(0, dtype=int)
    every = max(1, round(measures.sampling_rate(time) / FOREARM_HZ))
    return np.arange(present[0], present[-1] + 1, every)


def without_spikes(time: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """``angle`` (T,) with the samples that stand out from their neighborhood set to NaN (see SPIKE_DEG)."""
    reach = max(1, round(SPIKE_WINDOW_S * measures.sampling_rate(time)))
    padded = np.pad(angle, reach, constant_values=np.nan)
    around = np.lib.stride_tricks.sliding_window_view(padded, 2 * reach + 1)
    with missing_is_fine():
        spike = np.abs(angle - np.nanmedian(around, axis=1)) > SPIKE_DEG
    return np.where(spike, np.nan, angle)


def on_grid(time: np.ndarray, values: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Filtered ``values`` (T,) at the times ``grid``, linearly interpolated between the two neighboring samples;
    NaN where either of them is NaN."""
    after = np.clip(np.searchsorted(time, grid), 1, len(time) - 1)
    share = (grid - time[after - 1]) / (time[after] - time[after - 1])
    out = values[after - 1] * (1.0 - share) + values[after] * share
    out[(share < -1e-9) | (share > 1.0 + 1e-9)] = np.nan
    return out


def read_over(grid: np.ndarray, series: np.ndarray, first: float, last: float) -> float:
    """Share of the analyzed time, ``first`` to ``last``, in which a series on the timeline ``grid`` has a value."""
    during = (grid >= first) & (grid <= last)
    return float(np.isfinite(series[during]).mean()) if during.any() else 0.0


def coverage(share: float, what: str, general: Trust) -> Trust:
    """Trust in a series that has a value for ``share`` of the analyzed time: ``general`` at best, lower when the
    share is small."""
    if share == 0.0:
        return Trust(UNAVAILABLE, [f"{what[:1].upper()}{what[1:]} could not be read at any time during the test."])
    if share < ESTIMATED_SHARE:
        return general.but(UNRELIABLE, f"{what[:1].upper()}{what[1:]} could be read for only {100 * share:.0f}% of the analyzed time; what it"
                           " did the rest of the time is not known.")
    if share < MEASURED_SHARE:
        return general.but(ESTIMATED, f"{what[:1].upper()}{what[1:]} could be read for {100 * share:.0f}% of the analyzed time; the rest of"
                           " the time is not included.")
    return general


def how_seen(hand: Hand3D, time: np.ndarray, used: np.ndarray, points, first: float, last: float) -> tuple[float, float]:
    """Of the samples ``used`` (T,) within the analyzed time, the share at which two cameras located every one of
    ``points``, and the share at which one of those points was hidden from a camera. (1, 0) where none was used."""
    during = used & (time >= first) & (time <= last)
    if not during.any():
        return 1.0, 0.0
    points = list(points)
    return float((hand.state[during][:, points] == TWO_VIEWS).all(axis=1).mean()), float(hand.occluded[during][:, points].any(axis=1).mean())


def timeline(skeleton: Skeleton3D, task: dict | None, review: dict, forearm: rom.Forearm | None) -> Timeline:
    """Every series of the tested hand, and the range of motion of its joints.

    ``task`` and ``review`` are as for ``measures.compute``. The hand, the analyzed
    time and the point of the hand whose path is drawn are chosen the same way as
    there. ``forearm`` is that hand's forearm as the depth images show it at the
    instants from ``forearm_instants``, or None when they were not read.
    """
    _, followed, _ = measures.analyze(skeleton, task, review)
    if not isinstance(followed, Followed):
        return nothing(followed)
    hand, track, time = followed.hand, followed.track, skeleton.time
    first, last = followed.first, followed.last
    every = round(ANALYSIS_HZ / CURVE_HZ)
    grid = track.time[::every]
    columns: list[tuple[dict, np.ndarray]] = []

    def add(key: str, label: str, unit: str, group: str, definition: str, values: np.ndarray, trust: Trust) -> None:
        # A series is judged over the analyzed time. One that has no value there is not drawn outside it either.
        columns.append(({"key": key, "label": label, "unit": unit, "group": group, "definition": definition, "status": trust.status,
                         "reasons": trust.reasons}, values if trust.status != UNAVAILABLE else np.full(len(grid), np.nan)))

    two_cameras = bool((hand.state == TWO_VIEWS).any())

    # The path of the followed point, with the same trust as the measures taken along it.
    along = coverage(track.followed_share(first, last), f"the {followed.point}", followed.along_path)
    followed_during = followed.seen & (time >= first) & (time <= last)
    if followed_during.any() and followed.by_two[followed_during].mean() < 0.5:
        along = along.but(ESTIMATED, f"Most of the time the {followed.point} was located by one camera only. One camera alone places the hand"
                          " less exactly than two do, and the path shows a small jump wherever a second camera joins in or drops out.")
    out_of_plane = np.full(len(track.time), np.nan)
    for movement in followed.used:
        out_of_plane[movement.start:movement.end + 1] = 100.0 * measures.off_plane(track.position[movement.start:movement.end + 1])
    no_movements = Trust(UNAVAILABLE, [measures.IN_PLACE.get((task or {}).get("task"), "No movement of the hand could be measured in this recording.")])
    jerky = along.but(ESTIMATED, "Jerk is the third derivative of position, and each derivative magnifies tracking jitter: part of what"
                      " this curve shows is jitter.")
    series = {"wrist_speed": (track.speed[::every], along), "acceleration": (track.acceleration[::every], along),
              "jerk": (track.jerk[::every], jerky), "height": (100.0 * track.position[::every, 2], along),
              "out_of_plane": (out_of_plane[::every], along if followed.used else no_movements)}

    # The fingertips, each followed the same way as the wrist.
    for name, tip in zip(FINGER_NAMES, FINGERTIPS):
        tip_seen = measures.joint_seen(hand, tip)
        speed = measures.follow(time, hand.xyz[:, tip], tip_seen).speed[::every]
        trust = coverage(read_over(grid, speed, first, last), "the fingertip", followed.general)
        seen_by_two, hidden = how_seen(hand, time, tip_seen, (tip,), first, last)
        if seen_by_two < 0.5:
            trust = trust.but(ESTIMATED, "Most of the time the fingertip was located by one camera only, which places it less exactly than"
                              " two do; its speed then reads higher than it was.")
        if hidden > 0.5:
            trust = trust.but(ESTIMATED, HIDDEN)
        series[f"tip_speed_{name}"] = (speed, trust)

    # Distances between fingertips, read the same way as the widest opening (measures.opening_summaries).
    for key, (one, other) in (("opening", (THUMB_TIP, INDEX_TIP)), ("finger_spread", (INDEX_TIP, LITTLE_TIP))):
        both = np.all([measures.joint_seen(hand, tip) & (hand.state[:, tip] == TWO_VIEWS) for tip in (one, other)], axis=0)
        distance = on_grid(time, 1000.0 * measures.smooth(time, np.linalg.norm(hand.xyz[:, one] - hand.xyz[:, other], axis=1), both), grid)
        if not two_cameras:
            trust = Trust(UNAVAILABLE, ["The hand was located by one camera only in this recording. The distance between two fingertips is"
                                        " measured only where two cameras locate both."])
            distance = np.full(len(grid), np.nan)
        else:
            trust = coverage(read_over(grid, distance, first, last), "the distance between the two fingertips", followed.general)
            if how_seen(hand, time, both, (one, other), first, last)[1] > 0.5:
                trust = trust.but(ESTIMATED, HIDDEN)
        series[key] = (distance, trust)

    for key, label, unit, group, definition in SERIES:
        add(key, label, unit, group, definition, *series[key])

    # The joints.
    side = review.get("hand") or hand.side
    side_settled = bool(review.get("hand")) or hand.side_evidence.get("agree") is True
    # No angle is read from samples where the palm does not have its usual length (the hand was assembled wrongly).
    angles = rom.hand_angles(np.where(rom.palm_in_shape(hand.xyz)[:, None, None], hand.xyz, np.nan), side)
    joints, rom_measures = [], []
    for joint in rom.JOINTS:
        if joint.from_forearm:
            values, trust = wrist_series(joint, hand, time, side, forearm, grid, first, last, followed.general)
        else:
            values, trust = joint_series(joint, hand, time, angles[joint.key], two_cameras, grid, first, last, followed.general)
        if joint.needs_side and side not in ("left", "right"):
            values, trust = np.full(len(grid), np.nan), Trust(UNAVAILABLE, [NEEDS_SIDE])
        elif joint.needs_side and not side_settled and trust.status != UNAVAILABLE:
            trust = trust.but(ESTIMATED, SIDE_FROM_ONE_SIGN)
        add(rom_key(joint.key), joint.label, "deg", GROUP_ROM, joint.definition + ANGLE_FILTERED, values, trust)
        entry, listed = summarize(joint, values[(grid >= first) & (grid <= last)], trust)
        joints.append(entry)
        rom_measures += listed

    values = np.column_stack([column for _, column in columns]).astype(np.float32)
    described_curves = {"t0": round(float(grid[0]), 4), "dt": every / ANALYSIS_HZ, "samples": len(grid), "file": "curves.f32",
                        "shape": list(values.shape), "dtype": "float32", "series": [entry for entry, _ in columns]}
    return Timeline(described_curves, values, {"joints": joints, "notes": list(ROM_NOTES)}, rom_measures)


def joint_series(joint: rom.Joint, hand: Hand3D, time: np.ndarray, angle: np.ndarray, two_cameras: bool, grid: np.ndarray,
                 first: float, last: float, general: Trust) -> tuple[np.ndarray, Trust]:
    """The series of an angle read from the skeleton alone, on the timeline ``grid``, and how far it is trusted.

    ``angle`` (T,) is the angle at each sample of the skeleton, ``two_cameras``
    whether two cameras ever located the hand. A finger angle is read where two
    cameras located every point it needs; in a one-camera recording it is read
    from that camera and should not be relied on. A palm angle is read wherever
    its points were located.
    """
    points = list(joint.points)
    seen = np.all([measures.joint_seen(hand, point) for point in points], axis=0)
    of_palm = joint.key in OF_THE_PALM
    if two_cameras and not of_palm:
        seen &= (hand.state[:, points] == TWO_VIEWS).all(axis=1)
    if joint.key != "palm_turn":
        with missing_is_fine():
            angle = np.where((angle < BENDS_BETWEEN_DEG[0]) | (angle > BENDS_BETWEEN_DEG[1]), np.nan, angle)
    angle = without_spikes(time, np.where(seen, angle, np.nan))
    seen &= np.isfinite(angle)
    values = on_grid(time, measures.smooth(time, np.where(seen, angle, 0.0), seen), grid)
    trust = coverage(read_over(grid, values, first, last), "the angle", general)
    by_two, hidden = how_seen(hand, time, seen, points, first, last)
    if not two_cameras and not of_palm:
        trust = trust.but(UNRELIABLE, ONE_CAMERA_FINGERS)
    elif by_two < 0.5:
        trust = trust.but(ESTIMATED, ONE_CAMERA_PALM)
    if hidden > 0.5:
        trust = trust.but(ESTIMATED, HIDDEN)
    return values, trust


def wrist_series(joint: rom.Joint, hand: Hand3D, time: np.ndarray, side: str, forearm: rom.Forearm | None, grid: np.ndarray,
                 first: float, last: float, general: Trust) -> tuple[np.ndarray, Trust]:
    """The series of a wrist angle on the timeline ``grid``, and how far it is trusted: an estimate at best."""
    if forearm is None:
        return np.full(len(grid), np.nan), Trust(UNAVAILABLE, [NO_DEPTH_READ])
    at = np.searchsorted(time, forearm.time)
    during = (forearm.time >= first) & (forearm.time <= last)
    found = during & (forearm.outcome == rom.FITTED)
    if len(at) < 2 or not found.any():
        failed = forearm.outcome[during & (forearm.outcome != rom.FITTED)]
        why = f", mostly because {rom.WHY_NOT[int(np.bincount(failed).argmax())]}" if len(failed) else ""
        return np.full(len(grid), np.nan), Trust(UNAVAILABLE, [f"The forearm could not be found behind the wrist at any time during the test{why}."])
    points = list(joint.points)
    seen = (np.all([measures.joint_seen(hand, point) for point in points], axis=0) & rom.palm_in_shape(hand.xyz))[at] & (forearm.outcome == rom.FITTED)
    angle = without_spikes(forearm.time, np.where(seen, rom.wrist_angles(hand.xyz[at], side, forearm.axis)[joint.key], np.nan))
    seen &= np.isfinite(angle)
    values = on_grid(forearm.time, measures.smooth(forearm.time, np.where(seen, angle, 0.0), seen), grid)
    cameras = "cameras see" if (forearm.cameras[found] > 1).mean() > 0.5 else "camera sees"
    trust = general.but(ESTIMATED, f"The forearm's direction is fitted to the surface of the arm that the depth {cameras} behind the wrist:"
                        " skin or a sleeve, seen from one side. The angle can be off by ten degrees or more.")
    share = read_over(grid, values, first, last)
    trust = coverage(share, "the angle", trust)
    failed = forearm.outcome[during & (forearm.outcome != rom.FITTED)]
    if 0.0 < share < MEASURED_SHARE and len(failed):
        trust = Trust(trust.status, [*trust.reasons, f"Where the forearm was not found, it was mostly because {rom.WHY_NOT[int(np.bincount(failed).argmax())]}."])
    used = np.zeros(len(time), bool)
    used[at[seen]] = True
    if how_seen(hand, time, used, points, first, last)[0] < 0.5:
        trust = trust.but(ESTIMATED, ONE_CAMERA_PALM)
    return values, trust


def summarize(joint: rom.Joint, during: np.ndarray, trust: Trust) -> tuple[dict, list[Measure]]:
    """The range of motion of one joint from its series over the analyzed time ``during``: its entry in result.rom, and
    its lowest, highest and range as measures."""
    seen = during[np.isfinite(during)]
    numbers = dict.fromkeys(("min", "max", "range", "typical"))
    if len(seen) and trust.status != UNAVAILABLE:
        low, middle, high = (round(float(q), DECIMALS["deg"]) for q in np.percentile(seen, [LOW_PERCENTILE, 50, HIGH_PERCENTILE]))
        numbers = {"min": low, "max": high, "range": round(high - low, DECIMALS["deg"]), "typical": middle}
    entry = {"key": joint.key, "label": joint.label, "definition": joint.definition, "unit": "deg", **numbers,
             "n": int(len(seen)) if numbers["min"] is not None else 0, "status": trust.status, "reasons": trust.reasons,
             "series": rom_key(joint.key)}
    over = (f" Over the timed part of the test; lowest and highest are the {LOW_PERCENTILE}nd and {HIGH_PERCENTILE}th percentile of the"
            " angle, so that a few samples in which tracking slipped do not set them.")
    listed = [Measure(f"rom_{joint.key}_{part}", f"{joint.label}: {word}", GROUP_ROM, Value(numbers[part], "deg", trust.status, trust.reasons),
                      f"The {said} of this angle. {joint.definition}{over}")
              for part, word, said in (("min", "lowest", "lowest value"), ("max", "highest", "highest value"),
                                       ("range", "range", "range (highest minus lowest value)"))]
    return entry, listed


def nothing(reason: str) -> Timeline:
    """The result when the tested hand could not be followed: no series, and every joint without a value."""
    trust = Trust(UNAVAILABLE, [reason])
    summaries = [summarize(joint, np.empty(0), trust) for joint in rom.JOINTS]
    return Timeline({}, np.empty((0, 0), np.float32), {"joints": [entry for entry, _ in summaries], "notes": list(ROM_NOTES)},
                    [measure for _, listed in summaries for measure in listed])
