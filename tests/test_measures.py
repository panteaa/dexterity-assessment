"""Movement measures, against synthetic hands whose every movement is known."""

import itertools
import json

import numpy as np
import pytest

from ue_assess import measures, results
from ue_assess.measures import (
    ANALYSIS_HZ, CUTOFF_HZ, CYCLES, FROM_BETWEEN, FROM_ENDS, HEADLINE, MEASURES, MIN_PAUSE_S, PATH_STEP_M, SETTLING_S,
    STOP_SPEED_M_S, TURN_BACK_M, compute, continuous_stretches, find_movements, follow, hand_length, lowpass, path_length,
    settled, sparc, stops, turning_points, workspace_extent,
)
from ue_assess.model import ESTIMATED, INFERRED, MEASURED, UNAVAILABLE, UNRELIABLE, Event
from ue_assess.pose.fuse import MAX_BRIDGE_S, MISSING, ONE_VIEW, TWO_VIEWS, Hand3D, Skeleton3D
from ue_assess.pose.hand_models import INDEX_TIP, THUMB_TIP, WRIST
from ue_assess.results import UNCERTAIN_MM

RATE_HZ = 60.0
# Where the synthetic wrist rests before its first reach: 10 cm above the table.
REST = np.array([0.40, 0.00, 0.10])
# Tracking jitter of the demo recordings: standard deviation per axis and sample.
JITTER_M = 0.0015

# A flat hand pointing along x: each joint relative to the wrist, in meters. The
# middle finger's bones measure 80, 40, 25 and 20 mm.
SHAPE = np.zeros((21, 3))
SHAPE[1:5] = [[0.025, 0.030, 0.0], [0.050, 0.045, 0.0], [0.070, 0.050, 0.0], [0.090, 0.050, 0.0]]
SHAPE[5:9] = [[0.080, 0.025, 0.0], [0.120, 0.025, 0.0], [0.145, 0.025, 0.0], [0.165, 0.025, 0.0]]
SHAPE[9:13] = [[0.080, 0.000, 0.0], [0.120, 0.000, 0.0], [0.145, 0.000, 0.0], [0.165, 0.000, 0.0]]
SHAPE[13:17] = [[0.075, -0.020, 0.0], [0.110, -0.020, 0.0], [0.135, -0.020, 0.0], [0.150, -0.020, 0.0]]
SHAPE[17:21] = [[0.065, -0.040, 0.0], [0.090, -0.040, 0.0], [0.105, -0.040, 0.0], [0.120, -0.040, 0.0]]
HAND_LENGTH_M = 0.165

# The reach most tests use: 24 cm in 0.8 s, 0.6 s of rest between reaches.
DURATION_S, LENGTH_M, DWELL_S, REACHES = 0.8, 0.24, 0.6, 8
PEAK_M_S = 1.875 * LENGTH_M / DURATION_S


# ---------------------------------------------------------------------------
# Synthetic hands
# ---------------------------------------------------------------------------


def minimum_jerk(tau: np.ndarray) -> np.ndarray:
    """Share of a minimum-jerk reach covered when the share ``tau`` of its duration has passed."""
    tau = np.clip(tau, 0.0, 1.0)
    return 10 * tau**3 - 15 * tau**4 + 6 * tau**5


def reach_starts(duration_s: float = DURATION_S, dwell_s: float = DWELL_S, reaches: int = REACHES, pause_s: float = 0.0) -> np.ndarray:
    """Moments at which the reaches of a shuttle begin."""
    return dwell_s + np.arange(reaches) * (duration_s + pause_s + dwell_s)


def shuttle(duration_s: float = DURATION_S, length_m: float = LENGTH_M, dwell_s: float = DWELL_S, reaches: int = REACHES,
            rate_hz: float = RATE_HZ, path: str = "straight", pause_s: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Time (T,) and wrist positions (T, 3) of a hand going to and fro between two places.

    The hand rests ``dwell_s``, then makes ``reaches`` minimum-jerk reaches of
    ``duration_s`` between two places ``length_m`` apart, resting ``dwell_s`` after
    each. ``path`` is "straight", "over" (a half circle standing upright on the
    table, as over a partition) or "aside" (a half circle lying on the table).
    With ``pause_s`` every reach is made in two halves with a stop between them.
    """
    starts = reach_starts(duration_s, dwell_s, reaches, pause_s)
    time = np.arange(round((starts[-1] + duration_s + pause_s + dwell_s) * rate_hz) + 1) / rate_hz
    along = np.zeros(len(time))  # share of the way from the first place to the second
    for k, start in enumerate(starts):
        clock = time - start
        if pause_s:
            half = duration_s / 2.0
            share = 0.5 * minimum_jerk(clock / half) + 0.5 * minimum_jerk((clock - half - pause_s) / half)
        else:
            share = minimum_jerk(clock / duration_s)
        along += share if k % 2 == 0 else -share
    bulge = np.sin(np.pi * along) / 2.0
    forward = along if path == "straight" else (1.0 - np.cos(np.pi * along)) / 2.0
    offset = np.column_stack([forward, bulge if path == "aside" else 0.0 * along, bulge if path == "over" else 0.0 * along])
    return time, REST + length_m * offset


def jittery(wrist: np.ndarray, seed: int = 0, sd_m: float = JITTER_M) -> np.ndarray:
    return wrist + np.random.default_rng(seed).normal(0.0, sd_m, wrist.shape)


def trembling(time: np.ndarray, radius_m: float = 0.004, turns_per_s: float = 4.5) -> np.ndarray:
    """Offsets (T, 3) of a hand that circles about its place over the table: a steady tremor."""
    angle = 2 * np.pi * turns_per_s * time
    return radius_m * np.column_stack([np.sin(angle), np.cos(angle), np.zeros(len(time))])


def make_hand(wrist: np.ndarray, side: str = "right", opening_m=0.03) -> Hand3D:
    """A rigid hand carried along ``wrist`` (T, 3), seen by both cameras throughout.

    ``opening_m`` is the distance from thumb tip to index tip: one number or one per sample.
    """
    xyz = wrist[:, None, :] + SHAPE[None]
    xyz[:, THUMB_TIP] = xyz[:, INDEX_TIP] + np.outer(np.broadcast_to(opening_m, len(wrist)), [0.0, 1.0, 0.0])
    return Hand3D(side=side, side_evidence={}, xyz=xyz, error_mm=np.full((len(wrist), 21), 3.0),
                  state=np.full((len(wrist), 21), TWO_VIEWS, dtype=np.uint8), occluded=np.zeros((len(wrist), 21), bool))


def lose(hand: Hand3D, samples: np.ndarray, joints=slice(None)) -> None:
    """Make the cameras miss the given joints of a hand at the given samples."""
    hand.xyz[samples, joints] = np.nan
    hand.error_mm[samples, joints] = np.nan
    hand.state[samples, joints] = MISSING


def events(kind: str, times, half_span_s: float = 0.02, confidence: str = "confirmed") -> list[dict]:
    return [Event(kind, float(t), float(t) - half_span_s, float(t) + half_span_s, confidence=confidence).to_dict() for t in times]


def a_test(name: str, happened: list[dict], start: float | None = None, end: float | None = None, hand: str | None = "right",
           hand_index: int | None = None) -> dict:
    """What a detector leaves in task.json, as far as the measures read it."""
    return {"task": name, "events": happened, "trial": {"start": start, "end": end}, "working_hand": hand, "working_hand_index": hand_index}


def run(time: np.ndarray, hands: list[Hand3D], task: dict | None = None, review: dict | None = None) -> tuple[dict, dict]:
    """Measures by key, and the curves, of a recording with the given hands."""
    result = compute(Skeleton3D(time=time, hands=hands, cameras_used=["front", "side"]), task, review or {})
    json.dumps(result, allow_nan=False)  # what is written to measures.json must be plain JSON
    return {m["key"]: m for m in result["measures"]}, result["curves"]


def value(found: dict, key: str) -> float:
    return found[key]["value"]["value"]


def reasons(found: dict, key: str) -> str:
    return " ".join(found[key]["value"]["reasons"])


@pytest.fixture(scope="module")
def plain() -> dict:
    """The measures of the standard shuttle, tracked without jitter."""
    time, wrist = shuttle()
    return run(time, [make_hand(wrist)])[0]


# ---------------------------------------------------------------------------
# Filtering and following
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rate_hz", [30.0, 60.0, 90.0])
def test_the_filter_cuts_off_at_6_hz_whatever_the_sampling_rate(rate_hz):
    time = np.arange(round(8 * rate_hz)) / rate_hz
    middle = slice(len(time) // 4, 3 * len(time) // 4)  # four seconds: whole periods of both waves
    for frequency, gain in ((1.0, 1.0), (CUTOFF_HZ, 2**-0.5)):
        passed = lowpass(np.sin(2 * np.pi * frequency * time), rate_hz)[middle]
        # amplitude from the mean square: the samples themselves need not fall on the crests
        assert np.sqrt(2 * np.mean(passed**2)) == pytest.approx(gain, abs=0.01 if frequency == 1.0 else 0.002)


def test_the_filter_does_not_shift_anything_in_time():
    time = np.arange(600) / RATE_HZ
    bump = np.exp(-0.5 * ((time - 4.0) / 0.1) ** 2)
    assert time[np.argmax(lowpass(bump, RATE_HZ))] == pytest.approx(4.0, abs=0.5 / RATE_HZ)


def test_a_stretch_ends_at_a_gap_longer_than_the_skeleton_bridges():
    time = np.arange(300) / RATE_HZ
    seen = np.ones(300, bool)
    short, long = round(0.8 * MAX_BRIDGE_S * RATE_HZ), round(2.0 * MAX_BRIDGE_S * RATE_HZ)
    seen[100:100 + short] = False
    seen[200:200 + long] = False
    assert continuous_stretches(time, seen) == [(0, 199), (200 + long, 299)]


def test_a_stretch_too_short_to_filter_is_left_out():
    time = np.arange(300) / RATE_HZ
    seen = np.zeros(300, bool)
    seen[:150] = True
    seen[200:200 + round(SETTLING_S * RATE_HZ)] = True
    assert continuous_stretches(time, seen) == [(0, 149)]
    assert continuous_stretches(time, np.zeros(300, bool)) == []


def test_nothing_is_filtered_or_differentiated_across_a_gap():
    time, wrist = shuttle()
    seen = np.ones(len(time), bool)
    gap = (time > 3.0) & (time < 3.5)
    seen[gap] = False
    wrist[gap] = 50.0  # whatever the array holds where the hand was not seen must not matter
    track = follow(time, wrist, seen)
    inside = (track.time > 3.0) & (track.time < 3.5)
    assert np.isnan(track.speed[inside]).all() and np.isnan(track.position[inside]).all()
    assert np.nanmax(track.speed) == pytest.approx(PEAK_M_S, rel=0.01)
    followed = [(round(float(track.time[a]), 2), round(float(track.time[b]), 2)) for a, b in track.stretches]
    assert followed == [(0.0, 3.0), (3.5, round(float(time[-1]), 2))]


def test_the_jitter_estimate_is_the_speed_a_jittery_hand_at_rest_reads():
    time = np.arange(round(60 * RATE_HZ)) / RATE_HZ
    still = jittery(np.tile(REST, (len(time), 1)))
    track = follow(time, still, np.ones(len(time), bool))
    assert track.jitter_speed == pytest.approx(np.sqrt(np.mean(track.speed**2)), rel=0.1)
    # 1.5 mm of jitter is too much for the usual stop speed, which is raised
    assert track.stop_speed == pytest.approx(3.0 * track.jitter_speed) and track.stop_speed > STOP_SPEED_M_S
    assert follow(time, np.tile(REST, (len(time), 1)), np.ones(len(time), bool)).stop_speed == STOP_SPEED_M_S


# ---------------------------------------------------------------------------
# Places, starts and ends
# ---------------------------------------------------------------------------


def test_turning_points_are_the_far_ends_of_a_shuttle():
    time, wrist = shuttle()
    turns = turning_points(wrist[:, :2])
    assert len(turns) == REACHES - 1
    for turn, x in zip(turns, itertools.cycle([REST[0] + LENGTH_M, REST[0]])):
        assert wrist[turn, 0] == pytest.approx(x, abs=1e-6)


def test_wandering_less_than_the_turn_back_distance_is_not_a_turn():
    time = np.arange(600) / RATE_HZ
    # no two points of this path are as far apart as the turn-back distance
    wander = 0.3 * TURN_BACK_M * np.column_stack([np.sin(2 * np.pi * 0.7 * time), np.cos(2 * np.pi * 0.5 * time)])
    assert turning_points(wander) == []
    assert len(turning_points(4.0 * wander)) > 0


def test_going_on_at_a_right_angle_is_not_turning_back():
    out = np.column_stack([np.linspace(0, 0.2, 100), np.zeros(100)])
    corner = np.concatenate([out, np.column_stack([np.full(100, 0.2), np.linspace(0, 0.2, 100)])])
    assert turning_points(corner) == []


def test_lifting_over_a_partition_is_not_turning_back():
    time, wrist = shuttle(path="over")
    assert len(turning_points(wrist[:, :2])) == REACHES - 1


@pytest.mark.parametrize("path", ["straight", "over", "aside"])
def test_turning_points_do_not_depend_on_how_densely_the_path_is_looked_back_from(path, monkeypatch):
    time, wrist = shuttle(path=path)
    track = follow(time, wrist, np.ones(len(time), bool))
    spaced = turning_points(track.position[:, :2])
    monkeypatch.setattr(measures, "LOOK_BACK_STEP_M", 0.0)  # every sample is looked from
    assert turning_points(track.position[:, :2]) == spaced and len(spaced) == REACHES - 1


def test_a_jittery_hand_at_rest_never_turns_back():
    time = np.arange(round(120 * RATE_HZ)) / RATE_HZ
    track = follow(time, jittery(np.tile(REST, (len(time), 1))), np.ones(len(time), bool))
    assert turning_points(track.position[:, :2]) == []
    assert find_movements(track.position, track.speed, track.stop_speed) == ([], False, False)


def test_a_stop_is_not_broken_up_by_a_brief_rise_and_must_last():
    speed = np.full(240, 0.5)
    speed[20:80] = 0.01  # half a second of rest ...
    speed[45:48] = 1.5 * STOP_SPEED_M_S  # ... with a flicker that stays under twice the stop speed
    speed[150:160] = 0.01  # a dip of 80 ms is no pause
    assert stops(speed, STOP_SPEED_M_S) == [(20, 79)]
    assert (79 - 20) / ANALYSIS_HZ >= MIN_PAUSE_S


def test_a_hand_that_stops_has_settled_where_its_speed_stops_falling():
    speed = np.array([0.50, 0.30, 0.10, 0.04, 0.02, 0.01, 0.03, 0.02, 0.40])
    assert settled(speed, 0.05, 0.15) == 5


def test_a_hand_that_does_not_stop_has_settled_where_its_speed_dips_before_picking_up():
    speed = np.array([0.50, 0.30, 0.20, 0.12, 0.14, 0.16, 0.30, 0.02])
    assert settled(speed, 0.05, 0.15) == 3
    # a ripple smaller than the stop speed is passed over; with no dip at all, the lowest point counts
    assert settled(np.array([0.50, 0.30, 0.20, 0.22, 0.12, 0.30]), 0.05, 0.15) == 4
    assert settled(np.array([0.50, 0.40, 0.30, 0.20]), 0.05, 0.15) == 3


def test_a_dip_that_stays_fast_is_a_ripple_on_the_way_and_is_passed_over():
    speed = np.array([0.50, 0.30, 0.20, 0.12, 0.14, 0.16, 0.30, 0.02])
    assert settled(speed, 0.05, 0.10) == 7  # the dip to 0.12 is not slow enough; the search goes on to the stop
    assert settled(speed[:7], 0.05, 0.10) == 3  # and where nothing slower follows, the lowest point counts after all


def test_a_hand_that_keeps_moving_has_settled_where_it_first_is_as_slow_as_it_gets():
    speed = np.array([0.60, 0.40, 0.20, 0.12, 0.13, 0.12, 0.13, 0.10])
    assert settled(speed, 0.05, 0.30) == 3  # not at the 0.10 it happens to reach four samples on


def test_settling_is_looked_for_beyond_a_rise_the_search_begins_on():
    speed = np.array([0.20, 0.30, 0.40, 0.25, 0.10, 0.30])
    assert settled(speed, 0.05, 0.15) == 4


def test_a_movement_runs_from_rest_to_rest():
    time, wrist = shuttle()
    track = follow(time, wrist, np.ones(len(time), bool))
    movements, cut_at_start, cut_at_end = find_movements(track.position, track.speed, track.stop_speed)
    assert len(movements) == REACHES and not cut_at_start and not cut_at_end
    for movement, start in zip(movements, reach_starts()):
        assert track.time[movement.start] == pytest.approx(start, abs=0.02)
        assert track.time[movement.end] == pytest.approx(start + DURATION_S, abs=0.02)
        assert movement.pauses == []


def test_a_path_that_begins_or_ends_under_way_is_not_a_whole_movement():
    time, wrist = shuttle()
    under_way = (time > reach_starts()[0] + 0.3 * DURATION_S) & (time < reach_starts()[-1] + 0.7 * DURATION_S)
    track = follow(time[under_way], wrist[under_way], np.ones(int(under_way.sum()), bool))
    movements, cut_at_start, cut_at_end = find_movements(track.position, track.speed, track.stop_speed)
    assert len(movements) == REACHES - 2 and cut_at_start and cut_at_end


def test_path_length_of_a_line_and_of_a_half_circle():
    line = np.column_stack([np.linspace(0, 0.2, 500), np.zeros(500), np.zeros(500)])
    assert path_length(line) == pytest.approx(0.2, abs=1e-9)
    angle = np.linspace(0, np.pi, 500)
    half_circle = 0.1 * np.column_stack([np.cos(angle), np.sin(angle), np.zeros(500)])
    assert path_length(half_circle) == pytest.approx(0.1 * np.pi, rel=0.002)


def test_path_length_does_not_grow_while_a_jittery_hand_rests():
    line = np.column_stack([np.linspace(0, 0.2, 200), np.zeros(200), np.zeros(200)])
    resting = np.tile(line[-1], (5000, 1)) + np.random.default_rng(1).normal(0.0, PATH_STEP_M / 5.0, (5000, 3))
    resting[-1] = line[-1]
    assert path_length(np.concatenate([line, resting])) == pytest.approx(0.2, rel=0.02)


# ---------------------------------------------------------------------------
# Smoothness
# ---------------------------------------------------------------------------


def test_sparc_gives_the_value_of_the_authors_example():
    # the example in the docstring of the reference implementation (Balasubramanian et al.)
    time = np.arange(-1, 1, 0.01)
    assert sparc(np.exp(-5 * time**2), 100.0) == pytest.approx(-1.41403, abs=5e-6)


@pytest.mark.parametrize("duration_s", [0.3, 1.0, 4.0])
@pytest.mark.parametrize("length_m", [0.05, 0.30])
@pytest.mark.parametrize("rate_hz", [30.0, 60.0, 120.0])
def test_sparc_of_a_minimum_jerk_reach_does_not_depend_on_duration_size_or_rate(duration_s, length_m, rate_hz):
    tau = np.arange(round(duration_s * rate_hz) + 1) / (duration_s * rate_hz)
    speed = length_m / duration_s * 30 * tau**2 * (1 - tau) ** 2
    assert sparc(speed, rate_hz) == pytest.approx(-1.40, abs=0.01)


def test_sparc_is_lower_for_a_movement_made_in_two_pieces():
    tau = np.arange(121) / 120.0
    bell = 30 * tau**2 * (1 - tau) ** 2
    assert sparc(np.concatenate([bell, bell]), 120.0) < -1.7


# ---------------------------------------------------------------------------
# A minimum-jerk reach, measured
# ---------------------------------------------------------------------------


def test_every_reach_of_a_shuttle_is_measured(plain):
    for key in ("movement_time", "movement_distance", "peak_speed", "time_to_peak_speed", "smoothness_sparc", "path_directness",
                "hand_height", "movements_with_pause"):
        assert plain[key]["n"] == REACHES and plain[key]["value"]["status"] == ESTIMATED
    # estimated only because no test window was given: that all of them could be measured is said by n, not by a reason
    (only,) = plain["movement_time"]["value"]["reasons"]
    assert "start and end of the test" in only


def test_a_minimum_jerk_reach_has_its_known_measures(plain):
    assert value(plain, "movement_time") == pytest.approx(DURATION_S, abs=0.02)
    assert value(plain, "movement_distance") == pytest.approx(100 * LENGTH_M, abs=0.1)
    assert value(plain, "peak_speed") == pytest.approx(PEAK_M_S, rel=0.005)
    mean_speed = value(plain, "movement_distance") / 100.0 / value(plain, "movement_time")
    assert value(plain, "peak_speed") / mean_speed == pytest.approx(1.875, rel=0.02)
    assert value(plain, "time_to_peak_speed") == pytest.approx(50.0, abs=1.0)
    assert value(plain, "smoothness_sparc") == pytest.approx(-1.40, abs=0.02)
    assert value(plain, "path_directness") == pytest.approx(1.0, abs=0.001)
    assert value(plain, "hand_height") == pytest.approx(100 * REST[2], abs=0.05)
    assert value(plain, "movements_with_pause") == 0.0


def test_spread_is_the_interquartile_range(plain):
    low, high = plain["movement_time"]["spread"]
    assert low <= value(plain, "movement_time") <= high and high - low < 0.02
    assert plain["movements_with_pause"]["spread"] is None


def test_handling_is_the_time_between_movements(plain):
    assert value(plain, "dwell_time") == pytest.approx(DWELL_S, abs=0.02)
    assert plain["dwell_time"]["n"] == REACHES - 1
    resting = (REACHES - 1) * DWELL_S
    assert value(plain, "handling_share") == pytest.approx(100 * resting / (resting + REACHES * DURATION_S), abs=1.0)


def test_workspace_and_tracking_of_a_shuttle(plain):
    # the hand spends most of its time at the two ends, so the percentiles reach them
    assert value(plain, "workspace_length") == pytest.approx(100 * LENGTH_M, abs=0.2)
    assert value(plain, "workspace_width") == pytest.approx(0.0, abs=0.05)
    assert value(plain, "tracked_share") == 100.0


@pytest.fixture(scope="module")
def at_three_rates() -> list[dict]:
    """The measures of one shuttle with a peg going in at every second reach, recorded at 30, 60 and 90 samples per second."""
    arrivals = reach_starts()[::2] + DURATION_S
    found = []
    for rate_hz in (30.0, 60.0, 90.0):
        time, wrist = shuttle(rate_hz=rate_hz)
        hand = make_hand(wrist, opening_m=opening_with_a_bump_per_cycle(time, arrivals[:-1], 0.060))
        found.append(run(time, [hand], a_test("9HPT", events("insert", arrivals), 0.0, float(time[-1])))[0])
    return found


@pytest.mark.parametrize("key", ["cycle_time_insert", *MEASURES])
def test_every_measure_is_the_same_at_30_60_and_90_samples_per_second(at_three_rates, key):
    at_30, at_60, at_90 = at_three_rates
    assert value(at_60, key) is not None
    for other in (at_30, at_90):
        assert other[key]["n"] == at_60[key]["n"] and other[key]["value"]["status"] == at_60[key]["value"]["status"]
        assert value(other, key) == pytest.approx(value(at_60, key), rel=0.02, abs=0.02)


@pytest.mark.parametrize("duration_s, length_m", [(0.5, 0.10), (0.5, 0.30), (1.5, 0.10), (1.5, 0.30), (3.0, 0.20)])
def test_measured_smoothness_does_not_depend_on_duration_or_size(duration_s, length_m):
    time, wrist = shuttle(duration_s, length_m, dwell_s=1.0, reaches=6)
    found, _ = run(time, [make_hand(wrist)])
    assert value(found, "smoothness_sparc") == pytest.approx(-1.40, abs=0.02)
    assert value(found, "movement_time") == pytest.approx(duration_s, abs=0.025)
    assert value(found, "time_to_peak_speed") == pytest.approx(50.0, abs=1.5)


@pytest.mark.parametrize("path", ["over", "aside"])
def test_directness_of_a_half_circle_is_two_over_pi(path):
    time, wrist = shuttle(path=path)
    found, _ = run(time, [make_hand(wrist)])
    assert found["path_directness"]["n"] == REACHES
    assert value(found, "path_directness") == pytest.approx(2 / np.pi, abs=0.005)
    assert value(found, "movement_distance") == pytest.approx(100 * LENGTH_M, abs=0.2)
    assert value(found, "peak_speed") == pytest.approx(PEAK_M_S * np.pi / 2, rel=0.01)
    assert value(found, "hand_height") == pytest.approx(100 * (REST[2] + (LENGTH_M / 2 if path == "over" else 0.0)), abs=0.1)


def test_a_pause_on_the_way_stays_inside_its_movement():
    pause_s = 0.5
    time, wrist = shuttle(pause_s=pause_s)
    found, curves = run(time, [make_hand(wrist)])
    assert found["movement_time"]["n"] == REACHES  # not twice as many, shorter ones
    assert value(found, "movement_time") == pytest.approx(DURATION_S + pause_s, abs=0.02)
    assert value(found, "movements_with_pause") == 100.0
    assert value(found, "smoothness_sparc") < -2.0
    assert value(found, "path_directness") == pytest.approx(1.0, abs=0.001)
    assert value(found, "dwell_time") == pytest.approx(DWELL_S, abs=0.02)
    assert len(curves["units"]) == REACHES


def test_a_stop_shorter_than_a_pause_is_not_counted():
    time, wrist = shuttle(pause_s=0.5 * MIN_PAUSE_S)
    found, _ = run(time, [make_hand(wrist)])
    assert found["movement_time"]["n"] == REACHES and value(found, "movements_with_pause") == 0.0


# ---------------------------------------------------------------------------
# Jitter, gaps and uncertain joints
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_jitter_as_in_the_recordings_changes_a_fast_reach_little(seed):
    duration_s, length_m = 0.5, 0.20  # peaks at 0.75 m/s
    time, wrist = shuttle(duration_s, length_m)
    found, _ = run(time, [make_hand(jittery(wrist, seed))], a_test("BBT", [], 0.0, float(time[-1])))
    assert found["movement_time"]["n"] == REACHES
    assert value(found, "movement_time") == pytest.approx(duration_s, rel=0.06)
    assert value(found, "movement_distance") == pytest.approx(100 * length_m, rel=0.03)
    assert value(found, "peak_speed") == pytest.approx(1.875 * length_m / duration_s, rel=0.03)
    assert value(found, "time_to_peak_speed") == pytest.approx(50.0, abs=4.0)
    # jitter can only roughen a speed profile: over 40 such recordings the value lay between -1.46 and -1.40
    assert -1.47 <= value(found, "smoothness_sparc") <= -1.39
    assert value(found, "path_directness") == pytest.approx(1.0, abs=0.015)
    assert value(found, "dwell_time") == pytest.approx(DWELL_S, rel=0.15)
    assert value(found, "movements_with_pause") == 0.0
    # Jitter of this size calls for a higher stop speed, and the value says so. The
    # reach is fast enough to stay clear of it.
    assert found["movement_time"]["value"]["status"] == ESTIMATED
    assert "Tracking was jittery" in reasons(found, "movement_time") and "slow for what" not in reasons(found, "movement_time")


def test_movements_too_slow_for_the_jitter_are_not_trusted():
    time, wrist = shuttle(duration_s=1.5, length_m=0.20, dwell_s=1.0, reaches=6)  # peaks at 0.25 m/s
    whole = a_test("9HPT", [], 0.0, float(time[-1]))
    found, _ = run(time, [make_hand(jittery(wrist))], whole)
    # with this jitter the hand counts as stopped below 0.09 m/s: the reaches peak at about 3 times that
    assert found["movement_time"]["value"]["status"] == UNRELIABLE
    assert "slow for what tracking can resolve" in reasons(found, "smoothness_sparc")
    assert value(found, "movement_time") < 0.8 * 1.5 and value(found, "smoothness_sparc") < -1.6  # and they do read short and rough
    # Without jitter the same reaches peak at 5 times the usual stop speed. They are
    # measured rightly here, but in a real recording that margin is thin: an estimate.
    clean, _ = run(time, [make_hand(wrist)], whole)
    assert clean["movement_time"]["value"]["status"] == ESTIMATED and "typically 5 times" in reasons(clean, "movement_time")
    assert value(clean, "movement_time") == pytest.approx(1.5, abs=0.02)
    # a reach peaking at 11 times the stop speed carries no such reservation
    time, wrist = shuttle()
    fast, _ = run(time, [make_hand(wrist)], a_test("9HPT", [], 0.0, float(time[-1])))
    assert fast["movement_time"]["value"]["status"] == MEASURED and "slow" not in reasons(fast, "movement_time")


@pytest.mark.parametrize("rate_hz", [30.0, 60.0, 120.0])
def test_the_jerk_that_jitter_gives_is_estimated_from_the_speed_it_gives(rate_hz):
    time = np.arange(0.0, 40.0, 1.0 / rate_hz)
    still = np.tile(REST, (len(time), 1))
    track = measures.follow(time, jittery(still, seed=3), np.ones(len(time), bool))
    assert track.jitter_jerk == pytest.approx(float(np.sqrt(np.nanmean(track.jerk**2))), rel=0.15)
    assert measures.follow(time, still, np.ones(len(time), bool)).jitter_jerk == 0.0


def test_the_log_dimensionless_jerk_of_slow_jittery_movements_is_not_relied_on():
    # The same reach made in 0.5 s and in 1.5 s, with the jitter of the recordings.
    whole = lambda time: a_test("BBT", [], 0.0, float(time[-1]))  # noqa: E731
    time, wrist = shuttle(duration_s=1.5, length_m=0.25, dwell_s=1.0, reaches=6)
    clean, _ = run(time, [make_hand(wrist)], whole(time))
    slow, _ = run(time, [make_hand(jittery(wrist))], whole(time))
    # jitter alone takes the value down by 4 or more, which is what a far less even movement would read
    assert value(slow, "smoothness_ldlj") < value(clean, "smoothness_ldlj") - 4.0
    assert slow["smoothness_ldlj"]["value"]["status"] == UNRELIABLE
    assert "tracking jitter alone gives" in reasons(slow, "smoothness_ldlj")
    assert "tracking jitter alone gives" not in reasons(clean, "smoothness_ldlj")
    # A fast reach keeps most of its jerk its own, and its other measures are not touched by this.
    time, wrist = shuttle(duration_s=0.5, length_m=0.25)
    fast, _ = run(time, [make_hand(jittery(wrist, sd_m=0.0003))], whole(time))
    assert fast["smoothness_ldlj"]["value"]["status"] in (MEASURED, ESTIMATED)
    assert "tracking jitter alone gives" not in reasons(fast, "smoothness_sparc")
    untouched, _ = run(time, [make_hand(wrist)], whole(time))
    assert untouched["smoothness_ldlj"]["value"]["status"] == untouched["smoothness_sparc"]["value"]["status"]
    assert "tracking jitter alone gives" not in reasons(untouched, "smoothness_ldlj")


def test_what_makes_a_measure_unreliable_is_its_first_reason():
    # The app shows an unreliable value with its first reason alone. Here one camera
    # alone saw most of the way (an estimate) and the reaches are too slow for the
    # jitter (unreliable): the slowness comes first.
    time, wrist = shuttle(duration_s=1.5, length_m=0.20, dwell_s=1.0, reaches=6)
    hand = make_hand(jittery(wrist))
    hand.state[(time % 1.0) < 0.5] = ONE_VIEW
    found, _ = run(time, [hand], a_test("9HPT", [], 0.0, float(time[-1])))
    for key in ("movement_time", "smoothness_sparc", "dwell_time"):
        unreliable = found[key]["value"]
        assert unreliable["status"] == UNRELIABLE
        assert "slow for what tracking can resolve" in unreliable["reasons"][0]
        assert any("seen by one camera only" in reason for reason in unreliable["reasons"][1:])


def test_a_worse_reservation_goes_before_the_others():
    trust = measures.Trust().but(ESTIMATED, "a").but(UNRELIABLE, "b").but(ESTIMATED, "c").but(UNRELIABLE, "d")
    assert (trust.status, trust.reasons) == (UNRELIABLE, ["b", "a", "c", "d"])
    assert measures.Trust(UNAVAILABLE, ["a"]).but(UNRELIABLE, "b").reasons == ["a", "b"]
    worse = measures.Trust(ESTIMATED, ["a"]).limited_by(measures.Trust(UNRELIABLE, ["b", "c"]))
    assert (worse.status, worse.reasons) == (UNRELIABLE, ["b", "c", "a"])
    assert measures.Trust(UNRELIABLE, ["a"]).limited_by(measures.Trust(UNRELIABLE, ["b"])).reasons == ["a", "b"]
    assert measures.Trust(UNRELIABLE, ["a"]).limited_by(measures.Trust(ESTIMATED, ["b"])).reasons == ["a", "b"]


@pytest.mark.parametrize("duration_s, from_ends, from_between",
                         [(1.0, ESTIMATED, MEASURED), (2.0, UNRELIABLE, ESTIMATED), (4.0, UNRELIABLE, UNRELIABLE)])
def test_slowness_costs_a_measure_according_to_what_it_is_read_from(duration_s, from_ends, from_between):
    # reaches of 20 cm that peak at 7.5, 3.75 and 1.9 times the stop speed
    time, wrist = shuttle(duration_s, 0.20, dwell_s=1.5, reaches=6)
    found, _ = run(time, [make_hand(wrist)], a_test("9HPT", [], 0.0, float(time[-1])))
    assert {found[key]["value"]["status"] for key in FROM_ENDS} == {from_ends}
    assert {found[key]["value"]["status"] for key in FROM_BETWEEN} == {from_between}
    assert found["hand_height"]["value"]["status"] == MEASURED and "slow" not in reasons(found, "hand_height")
    assert ("highest speed read" in reasons(found, "peak_speed")) == (from_between != MEASURED)
    assert "read shorter and less smooth" in reasons(found, "movement_time")


def test_the_speed_of_a_hand_at_its_stillest():
    time, wrist = shuttle()
    everything = np.ones(len(time), bool)
    assert follow(time, wrist, everything).stillest_speed() == pytest.approx(0.0, abs=1e-6)
    assert follow(time, jittery(wrist), everything).stillest_speed() < STOP_SPEED_M_S
    # a circle of 4 mm radius traced 4.5 times a second moves at 0.11 m/s, of which the filter leaves 0.09
    assert follow(time, wrist + trembling(time), everything).stillest_speed() == pytest.approx(0.09, abs=0.01)


def test_a_hand_that_is_never_still_is_said_to_be():
    time, wrist = shuttle()
    found, _ = run(time, [make_hand(wrist + trembling(time))], a_test("9HPT", [], 0.0, float(time[-1])))
    for key in (*FROM_ENDS, *FROM_BETWEEN):
        assert found[key]["value"]["status"] == ESTIMATED
        assert "The hand was never still in this recording: even at its stillest it moved at 0.09 m/s" in reasons(found, key)
    assert found["hand_height"]["value"]["status"] == MEASURED
    # the tremor hides the slow first and last part of every reach, as the value says
    assert 0.6 * DURATION_S < value(found, "movement_time") < DURATION_S
    assert "read shorter and less smooth" in reasons(found, "movement_time")


def test_slow_movements_of_a_hand_that_is_never_still_are_not_trusted():
    time, wrist = shuttle(2.0, 0.20, dwell_s=1.5, reaches=6)  # peaks at 0.19 m/s, twice the tremor's own speed
    found, _ = run(time, [make_hand(wrist + trembling(time))], a_test("9HPT", [], 0.0, float(time[-1])))
    assert {found[key]["value"]["status"] for key in FROM_ENDS} == {UNRELIABLE}
    assert "never still" in reasons(found, "smoothness_sparc") and found["hand_height"]["value"]["status"] == MEASURED


def test_a_gap_inside_a_movement_leaves_it_counted_but_not_measured():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    third = reach_starts()[2]
    lose(hand, (time > third + 0.3) & (time < third + 0.3 + 2 * MAX_BRIDGE_S))
    found, curves = run(time, [hand])
    assert found["movement_time"]["n"] == REACHES - 1
    assert (f"{REACHES - 1} of {REACHES} movements could be measured (1 interrupted by a gap in tracking); those that could not may"
            " have differed from those that could.") in reasons(found, "movement_time")
    assert value(found, "movement_time") == pytest.approx(DURATION_S, abs=0.02)
    assert not any(a < third + 0.4 < b for a, b in curves["units"])
    # The movements on either side of the lost one do not follow one another directly, so the lost one takes two pairs with it.
    assert found["dwell_time"]["n"] == REACHES - 3
    assert (f"{REACHES - 3} of {REACHES - 1} pairs of movements that followed one another directly could be measured"
            " (2 lost with a movement that could not be measured)") in reasons(found, "dwell_time")
    assert value(found, "tracked_share") < 100.0


def test_a_movement_cut_off_where_tracking_ends_takes_its_pair_with_it():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    lose(hand, time > reach_starts()[-1] + 0.3)  # the hand is lost during the last reach and not found again
    found, _ = run(time, [hand], a_test("9HPT", [], 0.0, float(time[-1])))
    assert found["movement_time"]["n"] == REACHES - 1 and "1 interrupted by a gap in tracking" in reasons(found, "movement_time")
    assert found["dwell_time"]["n"] == REACHES - 2
    assert (f"{REACHES - 2} of {REACHES - 1} pairs of movements that followed one another directly could be measured"
            " (1 lost with a movement that could not be measured)") in reasons(found, "dwell_time")


def test_handling_is_trusted_no_further_than_the_pairs_of_movements_it_is_read_from():
    reaches = 20
    time, wrist = shuttle(reaches=reaches)
    hand = make_hand(wrist)
    for start in reach_starts(reaches=reaches)[2::4]:  # a gap cuts every fourth reach
        lose(hand, (time > start + 0.3) & (time < start + 0.3 + 2 * MAX_BRIDGE_S))
    found, _ = run(time, [hand], a_test("9HPT", [], 0.0, float(time[-1])))
    # 15 of the 20 movements could be measured: the movement measures are estimates.
    assert found["movement_time"]["n"] == 15 and found["movement_time"]["value"]["status"] == ESTIMATED
    # Each lost movement took the pair before it and the pair after it: 9 of the 19 pairs are left, too few to represent the rest.
    assert found["dwell_time"]["n"] == 9
    for key in ("dwell_time", "handling_share"):
        assert found[key]["value"]["status"] == UNRELIABLE
        assert "Only 9 of 19 pairs of movements that followed one another directly could be measured" in reasons(found, key)


def test_a_gap_the_skeleton_would_bridge_is_bridged():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    third = reach_starts()[2]
    lose(hand, (time > third + 0.3) & (time < third + 0.3 + 0.6 * MAX_BRIDGE_S))
    found, _ = run(time, [hand])
    assert found["movement_time"]["n"] == REACHES
    assert value(found, "peak_speed") == pytest.approx(PEAK_M_S, rel=0.01)


def test_an_uncertain_wrist_counts_as_not_seen():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    third = reach_starts()[2]
    doubtful = (time > third + 0.3) & (time < third + 0.3 + 2 * MAX_BRIDGE_S)
    hand.error_mm[doubtful, WRIST] = 2.0 * UNCERTAIN_MM
    hand.xyz[doubtful, WRIST] += 0.05  # and where it is put, 5 cm off, must not show
    found, _ = run(time, [hand])
    assert found["movement_time"]["n"] == REACHES - 1
    assert "1 interrupted by a gap in tracking" in reasons(found, "movement_time")
    assert value(found, "peak_speed") == pytest.approx(PEAK_M_S, rel=0.01)


def test_a_movement_seen_less_than_half_the_time_is_not_measured():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    third = reach_starts()[2]
    # seen for two samples in every eight: no gap too long to bridge, but mostly guesswork
    assert 7 / RATE_HZ < MAX_BRIDGE_S
    flicker = (time > third) & (time < third + DURATION_S) & (np.arange(len(time)) % 8 >= 2)
    hand.error_mm[flicker, WRIST] = 2.0 * UNCERTAIN_MM
    found, _ = run(time, [hand])
    assert found["movement_time"]["n"] == REACHES - 1
    assert "1 tracked too poorly" in reasons(found, "movement_time")
    # Within one stretch of tracking too, it takes with it the pair it formed with the movement before it and the one after it.
    assert found["dwell_time"]["n"] == REACHES - 3
    assert (f"{REACHES - 3} of {REACHES - 1} pairs of movements that followed one another directly could be measured"
            " (2 lost with a movement that could not be measured)") in reasons(found, "dwell_time")


def test_one_camera_most_of_the_way_is_said():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    hand.state[(time % 1.0) < 0.5] = ONE_VIEW
    found, _ = run(time, [hand], a_test("9HPT", [], 0.0, float(time[-1])))
    assert found["movement_time"]["value"]["status"] == ESTIMATED
    assert "seen by one camera only" in reasons(found, "movement_time")
    assert found["movement_time"]["n"] == REACHES


def test_the_palm_center_is_followed_when_the_wrist_is_poorly_tracked():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    hand.error_mm[(time % 2.0) < 0.6, WRIST] = 2.0 * UNCERTAIN_MM  # the wrist is doubtful for 0.6 s in every 2 s
    found, _ = run(time, [hand], a_test("9HPT", events("insert", np.arange(1.0, 10.5, 1.5)), 0.0, float(time[-1])))
    for key in ("movement_time", "workspace_length", "tracked_share"):
        assert "center of the palm was followed instead" in reasons(found, key) and found[key]["value"]["status"] == ESTIMATED
        # and the value says which point it was taken from, so that it is not compared with one taken from the wrist
        assert found[key]["point"] == "center of the palm"
    assert found["movement_time"]["n"] == REACHES and value(found, "tracked_share") == 100.0
    assert value(found, "peak_speed") == pytest.approx(PEAK_M_S, rel=0.01)
    # the opening of the fingers and the time per item are not read from the point that is followed
    assert found["opening_max"]["value"]["status"] == MEASURED and "palm" not in reasons(found, "opening_max")
    assert found["opening_max"]["point"] is None and found["cycle_time_insert"]["point"] is None


def test_the_wrist_is_kept_when_the_palm_is_tracked_no_better():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    lose(hand, (time % 2.0) < 0.6)  # the whole hand is lost, not only the wrist
    found, _ = run(time, [hand], a_test("9HPT", [], 0.0, float(time[-1])))
    assert "center of the palm" not in reasons(found, "tracked_share")
    assert {found[key]["point"] for key in ("movement_time", "dwell_time", "tracked_share", "workspace_width")} == {"wrist"}
    assert value(found, "tracked_share") == pytest.approx(70.0, abs=4.0)
    assert found["workspace_length"]["value"]["status"] == ESTIMATED


# ---------------------------------------------------------------------------
# The test's own events: window, cycles, opening
# ---------------------------------------------------------------------------


def test_only_movements_inside_the_timed_part_are_measured():
    time, wrist = shuttle()
    starts = reach_starts()
    window = a_test("9HPT", [], float(starts[2]) - 0.2, float(starts[5]) + DURATION_S + 0.2)
    found, curves = run(time, [make_hand(wrist)], window)
    assert found["movement_time"]["n"] == 4 and found["movement_time"]["value"]["status"] == UNRELIABLE  # four is few
    assert all(window["trial"]["start"] <= a and b <= window["trial"]["end"] for a, b in curves["units"])


def test_the_clinicians_start_and_end_overrule_the_detectors():
    time, wrist = shuttle()
    starts = reach_starts()
    detected = a_test("9HPT", [], float(starts[2]) - 0.2, float(starts[5]) + DURATION_S + 0.2)
    found, _ = run(time, [make_hand(wrist)], detected, {"trial_start_s": 0.0, "trial_end_s": float(time[-1])})
    assert found["movement_time"]["n"] == REACHES and found["movement_time"]["value"]["status"] == MEASURED
    assert found["movement_time"]["value"]["reasons"] == []  # nothing limits it, so it has no reasons


def test_cycle_time_is_the_time_between_consecutive_events_of_a_kind():
    time, wrist = shuttle()
    arrivals = reach_starts()[::2] + DURATION_S  # a peg goes in at the end of every reach to the far place
    found, _ = run(time, [make_hand(wrist)], a_test("9HPT", events("insert", arrivals) + events("remove", [9.0]), 0.0, float(time[-1])))
    period = 2 * (DURATION_S + DWELL_S)
    assert value(found, "cycle_time_insert") == pytest.approx(period, abs=1e-3)
    assert found["cycle_time_insert"]["n"] == len(arrivals) - 1
    assert found["cycle_time_insert"]["spread"] == pytest.approx((period, period), abs=1e-3)
    assert found["cycle_time_insert"]["value"]["status"] == UNRELIABLE  # three intervals are few
    assert found["cycle_time_remove"]["value"]["status"] == UNAVAILABLE and found["cycle_time_remove"]["n"] == 0


def test_an_event_that_was_only_inferred_does_not_bound_a_cycle():
    happened = events("transfer", [1.0, 2.0, 3.0, 4.0, 6.0, 7.0, 8.0, 9.0, 10.0]) + events("transfer", [5.0], confidence=INFERRED)
    found, _ = run(*(lambda time, wrist: (time, [make_hand(wrist)]))(*shuttle()), a_test("BBT", happened, 0.0, 11.0))
    assert found["cycle_time_transfer"]["n"] == 7  # nine intervals, two of them ending on the inferred event
    assert value(found, "cycle_time_transfer") == pytest.approx(1.0)
    assert "7 of 9 intervals could be measured (2 with an end that was not seen happening)" in reasons(found, "cycle_time_transfer")
    assert found["cycle_time_transfer"]["value"]["status"] == ESTIMATED


def test_an_event_that_is_not_an_item_of_the_score_is_left_out_of_the_cycles():
    happened = events("transfer", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    thrown = events("transfer", [4.5])[0]
    thrown["evidence"] = {"counted": False}  # a block thrown over: listed for the clinician, not a carry
    found, _ = run(*(lambda time, wrist: (time, [make_hand(wrist)]))(*shuttle()), a_test("BBT", happened + [thrown], 0.0, 11.0))
    assert found["cycle_time_transfer"]["n"] == 5 and value(found, "cycle_time_transfer") == pytest.approx(1.0)
    assert "intervals" not in reasons(found, "cycle_time_transfer") or "not seen happening" not in reasons(found, "cycle_time_transfer")


def test_loosely_timed_events_make_the_cycle_time_an_estimate():
    tight = a_test("BBT", events("transfer", np.arange(1.0, 9.5, 1.0), half_span_s=0.02), 0.0, 11.0)
    loose = a_test("BBT", events("transfer", np.arange(1.0, 9.5, 1.0), half_span_s=0.4), 0.0, 11.0)
    time, wrist = shuttle()
    assert run(time, [make_hand(wrist)], tight)[0]["cycle_time_transfer"]["value"]["status"] == MEASURED
    found = run(time, [make_hand(wrist)], loose)[0]
    assert found["cycle_time_transfer"]["value"]["status"] == ESTIMATED
    assert "only to within about 0.4 s" in reasons(found, "cycle_time_transfer")


def test_events_outside_the_timed_part_are_left_out():
    happened = events("turn", [0.5, 1.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.5])
    found, _ = run(*(lambda time, wrist: (time, [make_hand(wrist)]))(*shuttle()), a_test("FDT", happened, 2.5, 8.5))
    assert found["cycle_time_turn"]["n"] == 5


def opening_with_a_bump_per_cycle(time: np.ndarray, cycle_starts: np.ndarray, widest_m: float) -> np.ndarray:
    """Fingers 20 mm apart, opening once per cycle to ``widest_m`` over half a second."""
    opening = np.full(len(time), 0.020)
    for start in cycle_starts:
        clock = time - (start + 0.4)
        inside = (clock > 0) & (clock < 0.5)
        opening[inside] += (widest_m - 0.020) * np.sin(np.pi * clock[inside] / 0.5) ** 2
    return opening


def test_widest_opening_per_cycle_in_millimeters_and_relative_to_the_hand():
    time, wrist = shuttle()
    turns = np.arange(1.0, 10.5, 1.5)
    hand = make_hand(wrist, opening_m=opening_with_a_bump_per_cycle(time, turns[:-1], 0.060))
    found, _ = run(time, [hand], a_test("FDT", events("turn", turns), 0.0, float(time[-1])))
    assert found["opening_max"]["n"] == len(turns) - 1 and found["opening_max"]["value"]["status"] == MEASURED
    assert value(found, "opening_max") == pytest.approx(60.0, abs=0.5)
    assert value(found, "opening_max_relative") == pytest.approx(100 * 0.060 / HAND_LENGTH_M, abs=0.3)
    # The hand's length is a fact the value rests on, not a reason to trust it less.
    assert found["opening_max_relative"]["detail"] == f"The hand measured {1000 * HAND_LENGTH_M:.0f} mm in this recording."
    assert found["opening_max_relative"]["value"]["reasons"] == []
    assert hand_length(hand) == pytest.approx(HAND_LENGTH_M, abs=1e-9)


def test_with_one_camera_the_opening_is_not_measured_and_the_reason_says_so():
    time, wrist = shuttle()
    turns = np.arange(1.0, 10.5, 1.5)
    hand = make_hand(wrist, opening_m=opening_with_a_bump_per_cycle(time, turns[:-1], 0.060))
    hand.state[:] = ONE_VIEW
    found, _ = run(time, [hand], a_test("FDT", events("turn", turns), 0.0, float(time[-1])))
    for key in ("opening_max", "opening_max_relative"):
        assert found[key]["value"]["status"] == UNAVAILABLE
        assert "located by one camera only" in reasons(found, key) and "both cameras located" not in reasons(found, key)


def test_opening_is_read_only_where_both_cameras_see_both_fingertips():
    time, wrist = shuttle()
    turns = np.arange(1.0, 10.5, 1.5)
    hand = make_hand(wrist, opening_m=opening_with_a_bump_per_cycle(time, turns[:-1], 0.060))
    hidden = (time > turns[1]) & (time < turns[3])  # two whole cycles
    hand.state[hidden, THUMB_TIP] = ONE_VIEW
    hand.xyz[hidden, THUMB_TIP] += 0.2  # a wild one-camera fingertip must not set the maximum
    found, _ = run(time, [hand], a_test("FDT", events("turn", turns), 0.0, float(time[-1])))
    assert found["opening_max"]["n"] == len(turns) - 3
    assert "2 in which both cameras located the two fingertips for less than half the time" in reasons(found, "opening_max")
    assert value(found, "opening_max") == pytest.approx(60.0, abs=0.5)


def test_an_opening_read_from_a_fingertip_that_one_camera_had_to_guess_is_an_estimate():
    time, wrist = shuttle()
    turns = np.arange(1.0, 10.5, 1.5)
    hand = make_hand(wrist, opening_m=opening_with_a_bump_per_cycle(time, turns[:-1], 0.060))
    hand.occluded[(time % 1.0) < 0.7, THUMB_TIP] = True  # the thumb is behind the hand for one camera most of the time
    found, _ = run(time, [hand], a_test("FDT", events("turn", turns), 0.0, float(time[-1])))
    for key in ("opening_max", "opening_max_relative"):
        assert found[key]["value"]["status"] == ESTIMATED and "could only guess where it was" in reasons(found, key)
    assert value(found, "opening_max") == pytest.approx(60.0, abs=0.5)
    hand.occluded[:] = False
    hand.occluded[(time % 1.0) < 0.3, THUMB_TIP] = True  # ... or only now and then
    found, _ = run(time, [hand], a_test("FDT", events("turn", turns), 0.0, float(time[-1])))
    assert found["opening_max"]["value"]["status"] == MEASURED


def test_without_cycles_or_hand_length_the_opening_is_unavailable():
    time, wrist = shuttle()
    found, _ = run(time, [make_hand(wrist)])
    assert found["opening_max"]["value"]["status"] == UNAVAILABLE and "no cycles" in reasons(found, "opening_max")
    hand = make_hand(wrist)
    hand.state[:, 10] = ONE_VIEW  # a joint of the middle finger never seen by both cameras
    found, _ = run(time, [hand], a_test("FDT", events("turn", np.arange(1.0, 10.5, 1.5)), 0.0, float(time[-1])))
    assert found["opening_max"]["value"]["status"] == MEASURED
    assert found["opening_max_relative"]["value"]["status"] == UNAVAILABLE
    assert "length of the hand could not be measured" in reasons(found, "opening_max_relative")


def test_a_test_done_in_one_place_has_no_movement_measures():
    time, wrist = shuttle()
    found, curves = run(time, [make_hand(wrist)], a_test("FDT", events("turn", np.arange(1.0, 10.5, 1.5)), 0.0, float(time[-1])))
    for key in measures.FROM_MOVEMENTS:
        assert found[key]["value"]["status"] == UNAVAILABLE and "turns each peg where it stands" in reasons(found, key)
    assert curves["units"] == [] and len(curves["speed"]["values"]) > 0
    assert value(found, "tracked_share") == 100.0 and found["workspace_length"]["value"]["status"] == MEASURED


# ---------------------------------------------------------------------------
# Which hand
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sides", [("right",), ("unknown",), ("right", "left"), ("unknown", "right"), ("left", "unknown", "right"),
                                   ("unknown", "unknown"), ("right", "right"), ("left", "right", "right")])
def test_the_hand_measured_is_the_hand_the_app_marks_as_tested(sides):
    time, wrist = shuttle(reaches=2)
    skeleton = Skeleton3D(time=time, hands=[make_hand(wrist, side) for side in sides])
    for working, named_side in itertools.product((None, 0, 1, 2, 7), (None, "left", "right")):
        task, review = {"working_hand_index": working}, {"hand": named_side}
        hand, assumption = measures.tested_hand(skeleton, task, review)
        assert hand is skeleton.hands[results.tested_hand_index(skeleton.hands, task, review)]
        if working is not None and working < len(sides):
            # The detector saw this hand do the test: nothing is assumed.
            assert hand is skeleton.hands[working] and assumption is None
        else:
            # Otherwise nothing is assumed only where exactly one hand answers to the side that was named.
            could_be = sides.count(named_side) if named_side in sides else len(sides)
            assert (assumption is None) == (could_be == 1)


def test_measures_describe_the_hand_the_clinician_named():
    time, wrist = shuttle()
    still = make_hand(np.tile(REST + [0.0, 0.3, 0.0], (len(time), 1)), "left")
    found, _ = run(time, [still, make_hand(wrist, "right")], a_test("9HPT", [], 0.0, float(time[-1]), hand="left"), {"hand": "right"})
    assert found["movement_time"]["n"] == REACHES
    found, _ = run(time, [still, make_hand(wrist, "right")], a_test("9HPT", [], 0.0, float(time[-1]), hand="left"))
    assert found["movement_time"]["value"]["status"] == UNAVAILABLE and "No movements were found." in reasons(found, "movement_time")


def test_an_unidentified_hand_among_several_is_said_to_be_assumed():
    time, wrist = shuttle()
    whole = a_test("9HPT", events("insert", np.arange(1.0, 10.5, 1.5)), 0.0, float(time[-1]), hand=None)
    found, _ = run(time, [make_hand(wrist, "unknown"), make_hand(wrist + [0.0, 0.3, 0.0], "unknown")], whole)
    for key in ("movement_time", "tracked_share", "workspace_length", "opening_max"):
        assert found[key]["value"]["status"] == ESTIMATED
        assert "More than one hand in view could have been the one tested" in reasons(found, key)
    assert found["cycle_time_insert"]["value"]["status"] == MEASURED  # the events do not depend on the hand that is followed


def test_a_second_hand_makes_the_choice_an_assumption_unless_the_detector_saw_which_one_worked():
    time, wrist = shuttle()
    whole = a_test("9HPT", [], 0.0, float(time[-1]), hand="right")
    therapist = make_hand(np.tile(REST + [0.0, 0.3, 0.0], (len(time), 1)), "right")
    found, _ = run(time, [make_hand(wrist, "right"), therapist], whole)
    assert found["movement_time"]["n"] == REACHES and "could have been the one tested" in reasons(found, "movement_time")
    # The clinician's naming a side settles it when only one hand is of that side.
    found, _ = run(time, [make_hand(wrist, "right"), make_hand(therapist.xyz[:, WRIST], "left")], whole, {"hand": "right"})
    assert found["movement_time"]["value"]["status"] == MEASURED
    # So does the detector, whatever the sides: here it saw the second hand in the list do the test.
    seen = a_test("9HPT", [], 0.0, float(time[-1]), hand="right", hand_index=1)
    found, _ = run(time, [therapist, make_hand(wrist, "right")], seen)
    assert found["movement_time"]["n"] == REACHES and found["movement_time"]["value"]["status"] == MEASURED


# ---------------------------------------------------------------------------
# Nothing to measure
# ---------------------------------------------------------------------------


def assert_all_unavailable(found: dict, because: str) -> None:
    assert set(MEASURES) <= set(found)
    for key in MEASURES:
        assert found[key]["value"] == {"value": None, "unit": MEASURES[key][2], "status": UNAVAILABLE, "reasons": [because]}


def test_no_hand():
    found, curves = run(np.arange(600) / RATE_HZ, [])
    assert_all_unavailable(found, "No hand was found in this recording.")
    assert curves == {} and found["cycle_time"]["value"]["status"] == UNAVAILABLE


def test_a_hand_that_was_never_located():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    lose(hand, np.ones(len(time), bool))
    found, curves = run(time, [hand], None)
    assert_all_unavailable(found, "The hand was not located at any time in this recording.")
    assert curves == {}


@pytest.mark.parametrize("samples", [0, 1])
def test_a_recording_of_no_length(samples):
    time, wrist = shuttle()
    found, _ = run(time[:samples], [make_hand(wrist[:samples])], {"task": None})
    assert all(found[key]["value"]["status"] == UNAVAILABLE for key in MEASURES)


def test_too_few_samples_per_second():
    time, wrist = shuttle(rate_hz=15.0)
    found, _ = run(time, [make_hand(wrist)])
    assert all("fewer than 24 times per second" in reasons(found, key) for key in MEASURES)


def test_a_hand_seen_only_in_snatches():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    lose(hand, (time % 1.0) > 0.2)  # a fifth of a second at a time: too short to filter
    found, _ = run(time, [hand])
    assert all("never followed for long enough" in reasons(found, key) for key in MEASURES)


def test_a_hand_not_followed_during_the_test():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    lose(hand, time > 4.0)
    found, _ = run(time, [hand], a_test("9HPT", [], 6.0, 10.0))
    assert all("not followed at any time during the test" in reasons(found, key) for key in MEASURES)


def test_a_test_no_longer_than_a_moment():
    time, wrist = shuttle()
    found, curves = run(time, [make_hand(wrist)], a_test("9HPT", [], 2.0, 2.004))  # holds one sample of the path
    assert value(found, "workspace_length") == 0.0 and value(found, "workspace_width") == 0.0
    assert found["movement_time"]["value"]["status"] == UNAVAILABLE and curves["units"] == []
    assert workspace_extent(np.array([[0.4, 0.1]])) == (0.0, 0.0)


def test_a_jittery_hand_that_rests_has_no_movements():
    time = np.arange(round(120 * RATE_HZ)) / RATE_HZ
    found, curves = run(time, [make_hand(jittery(np.tile(REST, (len(time), 1))))], a_test("BBT", [], 0.0, float(time[-1])))
    assert found["movement_time"]["value"]["reasons"] == ["No movements were found."] and curves["units"] == []
    assert value(found, "workspace_length") < 0.5  # centimeters: the jitter that is left after filtering


def test_a_hand_that_does_not_move_has_no_movements():
    time = np.arange(600) / RATE_HZ
    found, curves = run(time, [make_hand(np.tile(REST, (len(time), 1)))], a_test("BBT", [], 0.0, 9.0))
    assert found["movement_time"]["value"] == {"value": None, "unit": "s", "status": UNAVAILABLE, "reasons": ["No movements were found."]}
    assert found["handling_share"]["value"]["status"] == UNAVAILABLE
    assert value(found, "tracked_share") == 100.0 and value(found, "workspace_length") == 0.0
    assert curves["units"] == [] and max(curves["speed"]["values"]) == 0.0


def test_no_test_recognized_and_no_events():
    time, wrist = shuttle()
    for task in (None, {"task": None, "notes": ["No test apparatus was recognized on the table."]}):
        found, _ = run(time, [make_hand(wrist)], task)
        assert found["cycle_time"]["value"]["status"] == UNAVAILABLE and "No test was recognized" in reasons(found, "cycle_time")
        assert found["movement_time"]["n"] == REACHES
    # A test that was recognized, but for which no events complete an item, is not said to be unrecognized.
    found, _ = run(time, [make_hand(wrist)], a_test("ARAT", events("insert", [1.0, 2.0, 3.0]), 0.0, float(time[-1])))
    assert reasons(found, "cycle_time") == "No events that complete one item are defined for this test."
    found, _ = run(time, [make_hand(wrist)], a_test("BBT", [], 0.0, float(time[-1])))
    assert found["cycle_time_transfer"]["value"]["status"] == UNAVAILABLE and found["cycle_time_transfer"]["n"] == 0


# ---------------------------------------------------------------------------
# What the app receives
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("test", ["9HPT", "BBT", "FDT", None])
def test_every_measure_is_listed_once_with_label_group_and_definition(test):
    time, wrist = shuttle()
    task = a_test(test, [], 0.0, float(time[-1])) if test else None
    result = compute(Skeleton3D(time=time, hands=[make_hand(wrist)]), task, {})
    keys = [m["key"] for m in result["measures"]]
    cycle_keys = [f"cycle_time_{part}{kind}" for kind in CYCLES[test] for part in ("", "cv_")] if test else ["cycle_time", "cycle_time_cv"]
    assert keys == [*cycle_keys, *MEASURES]
    for m in result["measures"]:
        assert m["group"] in ("Timing", "Movement", "Hand opening", "Tracking")
        assert m["label"] and m["definition"].endswith(".")
        assert m["value"]["status"] in (MEASURED, ESTIMATED, UNRELIABLE, UNAVAILABLE)
        assert (m["value"]["value"] is None) == (m["value"]["status"] == UNAVAILABLE)
    headline = [m["key"] for m in result["measures"] if m["headline"]]
    assert 1 <= len(headline) <= 4 and set(headline) == set(HEADLINE[test])


def test_definitions_do_not_change_from_one_recording_to_the_next():
    time, wrist = shuttle()
    one = run(time, [make_hand(wrist)])[0]
    other = run(time, [make_hand(jittery(wrist))], a_test("BBT", [], 0.0, float(time[-1])))[0]
    assert all(one[key]["definition"] == other[key]["definition"] and one[key]["label"] == other[key]["label"] for key in MEASURES)


def test_the_speed_curve_covers_the_recording_at_about_30_per_second():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    lose(hand, (time > 3.0) & (time < 3.5))
    _, curves = run(time, [hand])
    speed = curves["speed"]
    assert speed["dt"] == pytest.approx(1 / 30.0) and speed["t0"] == 0.0
    at = speed["t0"] + speed["dt"] * np.arange(len(speed["values"]))
    assert at[-1] == pytest.approx(time[-1], abs=speed["dt"])
    missing = np.array([v is None for v in speed["values"]])
    assert missing[(at > 3.05) & (at < 3.45)].all() and not missing[(at < 2.95) | (at > 3.55)].any()
    assert max(v for v in speed["values"] if v is not None) == pytest.approx(PEAK_M_S, rel=0.02)
    assert len(curves["units"]) == REACHES - 1 and all(a < b for a, b in curves["units"])


def test_workspace_extent_is_measured_along_the_hands_own_directions():
    rng = np.random.default_rng(3)
    box = np.column_stack([rng.uniform(-0.15, 0.15, 20000), rng.uniform(-0.04, 0.04, 20000)])
    turn = np.array([[np.cos(0.7), -np.sin(0.7)], [np.sin(0.7), np.cos(0.7)]])
    for xy in (box, box @ turn.T + [0.5, -0.2]):
        length, width = workspace_extent(xy)
        assert length == pytest.approx(0.95 * 0.30, abs=0.005) and width == pytest.approx(0.95 * 0.08, abs=0.003)


# ---------------------------------------------------------------------------
# Smoothness by jerk, sub-movements, planarity, regularity
# ---------------------------------------------------------------------------


def test_log_dimensionless_jerk_of_a_minimum_jerk_reach_is_minus_5_32():
    for duration_s, length_m, rate_hz in ((0.8, 0.24, 120.0), (2.0, 0.05, 120.0), (0.5, 0.6, 1000.0)):
        tau = np.arange(round(duration_s * rate_hz) + 1) / (duration_s * rate_hz)
        jerk = length_m / duration_s**3 * (60 - 360 * tau + 360 * tau**2)
        found = measures.log_dimensionless_jerk(np.abs(jerk), 1.875 * length_m / duration_s, rate_hz)
        assert found == pytest.approx(-np.log(720 / 1.875**2), abs=0.01)


@pytest.mark.parametrize("duration_s, length_m", [(0.8, 0.24), (1.6, 0.10), (0.5, 0.40)])
def test_measured_jerk_smoothness_is_near_the_known_value_whatever_the_duration_or_size(duration_s, length_m):
    # The low-pass filter takes a little of the jerk away at either end of a reach, so the value reads slightly high.
    time, wrist = shuttle(duration_s=duration_s, length_m=length_m)
    assert value(run(time, [make_hand(wrist)])[0], "smoothness_ldlj") == pytest.approx(-5.32, abs=0.2)


def test_a_movement_made_in_two_pieces_is_less_smooth_by_jerk_and_has_two_sub_movements(plain):
    time, wrist = shuttle(pause_s=0.4)
    halting = run(time, [make_hand(wrist)])[0]
    assert value(plain, "submovements") == 1.0 and value(halting, "submovements") == 2.0
    assert value(halting, "smoothness_ldlj") < value(plain, "smoothness_ldlj") - 2.0


def test_sub_movements_are_the_peaks_of_speed_that_stand_out():
    clock = np.arange(0.0, 1.0, 1 / measures.ANALYSIS_HZ)
    one = np.sin(np.pi * clock)
    assert measures.count_submovements(one, 0.05) == 1
    assert measures.count_submovements(one + 0.3 * np.sin(3 * np.pi * clock), 0.05) == 2
    # A ripple smaller than a tenth of the peak is not a movement of its own, nor is one that jitter could make.
    assert measures.count_submovements(one + 0.02 * np.sin(12 * np.pi * clock), 0.001) == 1
    assert measures.count_submovements(0.1 * (one + 0.3 * np.sin(3 * np.pi * clock)), 0.05) == 1


def test_distance_from_the_plane_of_a_path():
    along = np.linspace(0.0, 1.0, 200)
    arc = np.column_stack([along, np.sin(np.pi * along), np.zeros(200)])
    tilt = np.linalg.qr(np.random.default_rng(2).normal(size=(3, 3)))[0]
    assert measures.off_plane(arc @ tilt.T + [0.3, 0.1, 0.2]) == pytest.approx(0.0, abs=1e-12)
    # Every other point 2 mm to one side of the plane and the rest 2 mm to the other.
    wavy = arc + np.outer(np.where(np.arange(200) % 2, 0.002, -0.002), [0.0, 0.0, 1.0])
    assert measures.off_plane(wavy @ tilt.T) == pytest.approx(0.002, abs=1e-4)


@pytest.mark.parametrize("path", ["straight", "over", "aside"])
def test_a_reach_along_a_line_or_an_arc_stays_in_its_plane(path):
    time, wrist = shuttle(path=path)
    assert value(run(time, [make_hand(wrist)])[0], "path_planarity") == pytest.approx(0.0, abs=0.05)


def test_a_reach_that_leaves_its_plane_is_measured_in_millimeters():
    time, wrist = shuttle(path="over")
    # A sideways swing that goes once to either side during each reach: seen from above the path becomes an S.
    swing = sum(np.where((time >= start) & (time <= start + DURATION_S), np.sin(2 * np.pi * (time - start) / DURATION_S), 0.0)
                for start in reach_starts())
    found = run(time, [make_hand(wrist + np.outer(0.01 * swing, [0.0, 1.0, 0.0]))])[0]
    # The swing is 10 mm to either side, 7 mm root mean square; the best plane tilts to take up part of it.
    assert 3.0 < value(found, "path_planarity") < 7.5


def sample_entropy_by_definition(pieces: list[np.ndarray], m: int, tolerance: float) -> float:
    def alike(length: int) -> int:
        stretches = [piece[k:k + length] for piece in pieces for k in range(len(piece) - m)]
        return sum(np.abs(a - b).max() <= tolerance for a, b in itertools.combinations(stretches, 2))
    return -np.log(alike(m + 1) / alike(m))


def test_sample_entropy_is_that_of_the_definition():
    signal = np.random.default_rng(5).normal(size=200)
    assert measures.sample_entropy([signal], 2, 0.3) == pytest.approx(sample_entropy_by_definition([signal], 2, 0.3), abs=1e-12)


def test_sample_entropy_of_noise_and_of_a_signal_that_repeats():
    noise = np.random.default_rng(1).normal(size=3000)
    # Two samples of noise are alike with probability erf(r / 2) whatever came before: 0.1125 at r = 0.2 standard deviations.
    assert measures.sample_entropy([noise], 2, 0.2 * noise.std()) == pytest.approx(2.185, abs=0.1)
    assert measures.sample_entropy([np.tile([0.0, 1.0, 0.0, -1.0], 100)], 2, 0.1) == pytest.approx(0.0, abs=1e-12)
    assert measures.sample_entropy([np.arange(50.0)], 2, 0.1) is None


def test_sample_entropy_compares_no_stretch_that_runs_across_a_gap():
    signal = np.random.default_rng(6).normal(size=300)
    pieces = [signal[:90], signal[90:170], signal[170:]]
    in_three = measures.sample_entropy(pieces, 2, 0.5)
    assert in_three == pytest.approx(sample_entropy_by_definition(pieces, 2, 0.5), abs=1e-12)
    assert in_three != pytest.approx(measures.sample_entropy([signal], 2, 0.5), abs=1e-6)
    # A piece too short to hold a stretch adds nothing.
    assert measures.sample_entropy([*pieces, signal[:2]], 2, 0.5) == pytest.approx(in_three, abs=1e-12)


def test_the_speed_of_a_shuttle_is_regular_and_that_of_a_jittery_hand_less_so(plain):
    time, wrist = shuttle()
    assert value(plain, "speed_entropy") == pytest.approx(0.1, abs=0.05)
    assert value(run(time, [make_hand(jittery(wrist))])[0], "speed_entropy") > value(plain, "speed_entropy")


def test_sample_entropy_is_not_given_for_less_than_ten_seconds_of_speed():
    time, wrist = shuttle(reaches=4)
    found = run(time, [make_hand(wrist)])[0]
    assert found["speed_entropy"]["value"]["status"] == UNAVAILABLE and "at least 10 s" in reasons(found, "speed_entropy")


# ---------------------------------------------------------------------------
# Cycles and phases
# ---------------------------------------------------------------------------


def test_cycle_time_variability_is_the_coefficient_of_variation():
    time, wrist = shuttle()
    placed = np.array([1.0, 2.0, 3.5, 4.5, 6.0, 7.0, 8.2])
    found = run(time, [make_hand(wrist)], a_test("9HPT", events("insert", placed), 0.0, float(time[-1])))[0]
    lengths = np.diff(placed)
    assert value(found, "cycle_time_cv_insert") == pytest.approx(100 * lengths.std(ddof=1) / lengths.mean(), abs=0.05)
    assert found["cycle_time_cv_insert"]["value"]["status"] == MEASURED and found["cycle_time_cv_insert"]["n"] == 6
    assert found["cycle_time_cv_insert"]["value"]["unit"] == "%"
    assert found["cycle_time_cv_remove"]["value"]["status"] == UNAVAILABLE


def test_variability_is_not_trusted_where_the_events_are_timed_as_loosely_as_the_times_differ():
    time, wrist = shuttle()
    placed = np.array([1.0, 2.0, 3.1, 4.0, 5.1, 6.0, 7.1])
    found = run(time, [make_hand(wrist)], a_test("9HPT", events("insert", placed, half_span_s=0.3), 0.0, float(time[-1])))[0]
    assert found["cycle_time_cv_insert"]["value"]["status"] == UNRELIABLE
    assert "uncertainty of the timing" in reasons(found, "cycle_time_cv_insert")


def test_variability_needs_two_intervals():
    time, wrist = shuttle()
    found = run(time, [make_hand(wrist)], a_test("BBT", events("transfer", [1.0, 2.0]), 0.0, float(time[-1])))[0]
    assert found["cycle_time_cv_transfer"]["value"]["status"] == UNAVAILABLE
    assert "Fewer than two intervals" in reasons(found, "cycle_time_cv_transfer")


def cycles_of(task: dict | None, review: dict | None = None) -> list[dict]:
    time, wrist = shuttle()
    return compute(Skeleton3D(time=time, hands=[make_hand(wrist)]), task, review or {})["cycles"]


def test_there_is_one_cycle_per_counted_event_numbered_within_its_kind():
    happened = events("insert", [2.0, 3.0, 4.5]) + events("remove", [6.0, 7.0])
    happened.append({**events("insert", [5.0])[0], "evidence": {"counted": False}})
    cycles = cycles_of(a_test("9HPT", happened, 1.0, 9.0))
    assert [(c["kind"], c["n"]) for c in cycles] == [("insert", 1), ("insert", 2), ("insert", 3), ("remove", 1), ("remove", 2)]
    assert [(c["t0"], c["t1"]) for c in cycles] == [(1.0, 2.0), (2.0, 3.0), (3.0, 4.5), (4.5, 6.0), (6.0, 7.0)]
    assert (cycles[0]["earliest"], cycles[0]["latest"]) == (1.98, 2.02)
    assert not any(c["uncertain"] for c in cycles)


def test_events_outside_the_timed_part_have_no_cycle_and_the_clinicians_times_decide():
    happened = events("transfer", [0.5, 2.0, 3.0, 9.5])
    assert [c["t1"] for c in cycles_of(a_test("BBT", happened, 1.0, 9.0))] == [2.0, 3.0]
    moved = {"trial_start_s": 0.0, "trial_end_s": 10.0}
    assert [c["t1"] for c in cycles_of(a_test("BBT", happened, 1.0, 9.0), moved)] == [0.5, 2.0, 3.0, 9.5]


def test_a_cycle_is_uncertain_when_its_event_was_inferred_or_may_have_changed_places_with_its_neighbor():
    happened = (events("insert", [2.0]) + events("insert", [3.0], confidence=INFERRED) + events("insert", [4.0], half_span_s=0.45)
                + events("insert", [5.0], half_span_s=0.45) + events("insert", [5.3], half_span_s=0.1) + events("insert", [7.0], half_span_s=0.6))
    cycles = cycles_of(a_test("9HPT", happened, 1.0, 9.0))
    # The spans of the third and the fourth stop 0.1 s short of each other; the fourth and the fifth overlap, and so
    # either may be the one that happened first. A wide span that reaches no neighbor's leaves its cycle where it is.
    assert [c["uncertain"] for c in cycles] == [False, True, False, True, True, False]


def test_loosely_timed_events_alone_do_not_make_every_cycle_uncertain():
    # As pegs are timed: each hidden by the fingers for most of a second, one after the other.
    happened = events("insert", [2.0, 3.5, 5.0, 6.5], half_span_s=0.5) + events("remove", [8.0, 9.0, 10.0], half_span_s=0.2)
    assert not any(c["uncertain"] for c in cycles_of(a_test("9HPT", happened, 1.0, 12.0)))
    # Spans that only touch do not overlap.
    touching = events("transfer", [2.0, 3.0, 4.0], half_span_s=0.5)
    assert not any(c["uncertain"] for c in cycles_of(a_test("BBT", touching, 1.0, 9.0)))
    # An event that does not count has no cycle and is no neighbor: it cannot make a counted one uncertain.
    beside = events("insert", [2.0, 4.0]) + [{**events("insert", [2.01])[0], "evidence": {"counted": False}}]
    assert not any(c["uncertain"] for c in cycles_of(a_test("9HPT", beside, 1.0, 9.0)))


def test_the_first_cycle_has_no_beginning_where_the_start_of_the_test_is_not_known():
    cycles = cycles_of(a_test("BBT", events("transfer", [2.0, 3.0])))
    assert [(c["t0"], c["t1"]) for c in cycles] == [(None, 2.0), (2.0, 3.0)]


def test_a_test_without_counted_events_has_no_cycles():
    assert cycles_of(None) == [] and cycles_of(a_test("9HPT", [], 0.0, 5.0)) == []


def test_phases_are_the_measured_movements_and_the_handling_between_them():
    time, wrist = shuttle()
    result = compute(Skeleton3D(time=time, hands=[make_hand(wrist)]), None, {})
    phases = result["phases"]
    assert [p["kind"] for p in phases] == ["movement", "handling"] * (REACHES - 1) + ["movement"]
    assert all(a["t1"] == b["t0"] for a, b in zip(phases[:-1], phases[1:]))
    for phase, start in zip(phases[::2], reach_starts()):
        assert phase["t0"] == pytest.approx(start, abs=0.05) and phase["t1"] == pytest.approx(start + DURATION_S, abs=0.05)
    assert [[p["t0"], p["t1"]] for p in phases[::2]] == result["curves"]["units"]


def test_handling_is_not_drawn_across_a_movement_that_could_not_be_measured():
    time, wrist = shuttle()
    hand = make_hand(wrist)
    third = reach_starts()[2]
    lose(hand, (time > third + 0.2) & (time < third + 0.6))
    phases = compute(Skeleton3D(time=time, hands=[hand]), None, {})["phases"]
    assert not any(p["t0"] < third + 0.4 < p["t1"] for p in phases)
    assert not any(p["kind"] == "handling" and third - DWELL_S - 0.1 < p["t0"] < third + DURATION_S + 0.1 for p in phases)


def test_a_hand_that_could_not_be_followed_has_no_phases_and_no_curves():
    result = compute(Skeleton3D(time=np.arange(100) / RATE_HZ, hands=[]), None, {})
    assert result["phases"] == [] and result["curves"] == {} and result["cycles"] == []


def test_the_sample_entropy_is_called_by_one_name_in_the_code_and_in_the_guide():
    from pathlib import Path
    label = measures.MEASURES["speed_entropy"][0]
    assert label == "Irregularity of speed (sample entropy)"
    guide = (Path(__file__).parent.parent / "docs" / "measures.md").read_text()
    assert f"| {label} |" in guide
    # The Measures tab lists every measure by group; no part of it is called "More measures".
    assert "More measures" not in guide
