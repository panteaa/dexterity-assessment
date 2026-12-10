"""Movement measures: how the tested hand traveled and handled during a test.

The score of a test comes from that test's detector. This module describes the
movement behind the score in numbers that can be tracked from one recording of a
patient to the next. Nothing here is compared with a norm, and no value is called
better or worse.

Smoothness, path length and similar numbers computed over a whole recording mostly
reflect how long the recording was and how much of it was tracked. Everything here
is therefore computed per *movement*: one travel of the hand from one place on the
table to another (dish to hole, one compartment to the other). The steps:

1. Follow one point of the hand: the wrist, or the center of the palm when the
   wrist was poorly tracked. Samples whose position is uncertain count as not seen.
   Gaps as short as those the skeleton itself bridges are bridged; a longer gap
   splits the path, and nothing is filtered or differentiated across it.
2. Low-pass filter each continuous stretch and resample it at a fixed rate, so a
   movement gives the same numbers whether the cameras ran at 30 or 60 frames per
   second.
3. Find the places the hand went to: the points where its path over the table
   turns back. A movement runs from one such point to the next. It starts where the
   hand's speed last settled before it left the first place and ends where the
   speed first settles at the second. The time between two movements is handling.
4. Measure each movement and report the median and interquartile range over
   movements, together with how many could be measured and how many could not.

The detector's events define the timed window, the cycle times and the cycles over
which the hand's opening is read. They are not used to cut the path into movements,
for three reasons. An event marks at most one end of a movement: no event says when
the hand was at the dish, or in the compartment the blocks come from. A block
crosses the partition in the middle of a movement. And an event that the hand hid
is timed no more precisely than the length of a movement, so cutting at events
would put their timing error into every movement.

The limit on these measures is how well a resting hand can be recognized. Tracking
jitter gives a hand that lies still a nonzero speed, and some hands are never still
(tremor, involuntary movement), so the slow first and last part of a slow movement
cannot be distinguished from rest. Each recording's jitter is estimated, and the
speed below which the hand counts as stopped is kept above it. The lowest speed the
hand showed is measured as well. Values taken from movements that were slow by
either standard are marked as less trustworthy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import CubicSpline
from scipy.signal import butter, find_peaks, sosfiltfilt

from ue_assess.model import (
    ESTIMATED, ESTIMATED_SHARE, INFERRED, MEASURED, MEASURED_SHARE, UNAVAILABLE, UNRELIABLE, Measure, Value, worst,
)
from ue_assess.pose.fuse import MAX_BRIDGE_S, ONE_VIEW, TWO_VIEWS, Hand3D, Skeleton3D
from ue_assess.pose.hand_models import INDEX_TIP, MIDDLE_TIP, PALM, THUMB_TIP, WRIST
from ue_assess.results import UNCERTAIN_MM, tested_hand_index

# Cut-off of the low-pass filter applied to positions: the frequency at which the
# filter, run forward and backward, passes 71% of the amplitude. Three things
# point to 6 Hz. Residual analysis (Winter, "Biomechanics and Motor Control of
# Human Movement") on the three demo recordings puts the balance between removed
# signal and remaining noise at 3.5 to 4.5 Hz for the wrist and at 4 to 7 Hz for the
# steadier palm center. The power of the wrist's position falls 600- to 4600-fold from 1 to 5 Hz
# and only 3- to 6-fold from 5 to 15 Hz, even in a healthy adult doing the Box and
# Blocks Test at full speed: above 5 Hz there is little left but jitter. And
# upper-limb studies filter at 6 Hz more often than at any other value (Alt Murphy
# et al. 2012 for reaching after stroke; Johansson and Häger 2019 for the
# Nine-Hole Peg Test).
#
# What 6 Hz costs: an ideal reach lasting 0.35 s loses 0.5% of its peak speed.
# Going from 6 to 12 Hz raised the median peak speed of the demo recordings by 7%
# (peg test) and 14% (block test), that of the steadier palm center by 5% and 6%,
# lowered the smoothness value by 0.15 and 0.16 and nearly doubled the jitter
# estimate; movement time, distance, path directness and height changed by 8% at
# most. The share of time spent handling rose from 30 to 33% and from 10 to 17%,
# because the stop speed rises with the jitter. So 6 Hz may clip the fastest
# movements by about 5%, equally in every recording, and everything else a higher
# cut-off adds is jitter.
CUTOFF_HZ = 6.0
# The filter needs headroom above its cut-off, and a speed needs a few samples
# within one movement. Below four samples per period of the cut-off (24 per second)
# nothing is measured from the hand's path or its opening.
MIN_RATE_HZ = 4.0 * CUTOFF_HZ
# One period of the cut-off: the time the filter's response to an edge takes to die
# away (to under 1%), and the shortest movement the filtered path can still show.
SETTLING_S = 1.0 / CUTOFF_HZ
# The filtered path is resampled at this rate, twice the cameras' usual 60 per
# second, so that starts, peaks and stops are read to about 8 ms whatever rate the
# recording was made at.
ANALYSIS_HZ = 120.0
# Rate of the speed curve handed to the timeline.
CURVE_HZ = 30.0

# Below this speed the hand counts as stopped. 0.05 m/s is within the range used for
# movement onset in reaching studies (such as 0.05 m/s, or 2 to 10% of the peak
# speed). It is also above what the wrist reads while it is merely being held over
# the apparatus: the quietest half second of the two well-tracked demo recordings
# read 0.031 and 0.036 m/s, tracking jitter and the hand's own small movements
# together. One value for all recordings keeps them comparable; it is not a share
# of each movement's own peak speed because jitter would hide such a share in slow
# movements.
STOP_SPEED_M_S = 0.05
# The stop speed must be at least this many times the jitter speed estimated for the
# recording (see jitter_speed). If it is not, it is raised for that recording and
# the measures say so. The estimate is on the low side: the one hand that lay still
# in the demo recordings, seen by one camera only, read 0.096 m/s against an estimate
# of 0.036. With the stop speed at three times the estimate, that hand was below it
# 70% of the time and never reached twice the stop speed (the speed that ends a
# stop), which is enough to detect that it had stopped.
JITTER_MARGIN = 3.0
# A stop is over once the speed exceeds this many times the stop speed. Jitter
# occasionally pushes the speed of a resting hand above the stop speed, but not to
# twice that, so jitter does not break up a stop.
RESTART_FACTOR = 2.0
# A stop during a movement counts as a pause from this length on: long enough to be
# seen on video, and far longer than the 0.01 to 0.03 s for which the filtered
# speed of a hand that reverses instantly is below the stop speed.
MIN_PAUSE_S = 0.2

# The hand has turned back when it has come this much closer again to somewhere it
# passed. In the demo recordings the wrist moved on by up to 5 cm while a peg was
# being put in, but never came back by more than 1.5 cm; the movements themselves
# were 8 cm and longer. With 2, 3 or 4 cm the same 33 movements were found on the
# peg test, and 94, 91 and 91 on the block test.
TURN_BACK_M = 0.03
# Whether the hand has turned back is judged against points of its path at least
# this far apart, not against every sample. Otherwise a hand that rests for ten
# minutes would be compared with each of its own 72 000 samples, when 3 to 28
# points cover the few millimeters it strays (simulated with 1.5 and 6 mm of
# jitter). Every sample lies within this distance of one of those points, so a turn
# is found when the hand has come back by between 3.0 and 3.6 cm. On the demo
# recordings the turning points are the same as when every sample is used.
LOOK_BACK_STEP_M = 0.1 * TURN_BACK_M
# When the hand does not stop, a dip in its speed can mark the start or end of a
# movement only if it goes below this share of the movement's highest speed. Where
# one movement of the demo recordings ran into the next, the speed between them
# dipped to at most 31% of the peak (8% typically). The share must stay below the
# dips that are not the start of a movement: one to 61%, made as the hand left a
# hole, and those of a simulated tremor (4 mm at 4.5 Hz) on a reach, which go down
# to between 40 and 52%. Any share from a quarter to a half gives the same values
# on the demo recordings.
DIP_SHARE = 1.0 / 3.0
# A place extends this share of the way toward the next place: within it the hand
# counts as not yet having left, or as having arrived. While a peg was being put
# in, the wrist moved on by 8 to 36% of the distance it had just traveled, and by a
# quarter or less in six insertions of nine. With 0.20 or 0.33 instead, the median
# movement time of the peg test changed by +5% and -2%; that of the block test did
# not change.
PLACE_SHARE = 0.25
# The length of a path is measured in straight steps of at least this length.
# Summing the distance from each sample to the next also sums the jitter, and a
# slow or pausing hand keeps accumulating it: a simulated straight reach with
# 1.5 mm of jitter came out 5% too long when it took 1.5 s and 80% too long when it
# took 10 s. A filtered position at rest stays within a few millimeters (2.3 mm
# standard deviation at worst in the demo recordings), so it never takes a step of
# 1 cm, while the bends of a real path are far larger. In steps of 1 cm both reaches
# came out about 1% too long, and a half circle of 10 cm radius under 0.1% too short.
PATH_STEP_M = 0.01

# Parameters of the spectral arc length as published (Balasubramanian et al. 2015,
# J NeuroEng Rehabil 12:112, and the authors' code): the spectrum is zero-padded
# to 2**4 times the next power of two, followed up to 10 Hz at most, and cut where
# it last exceeds 5% of its largest value. Kept as published so that values can be
# compared with those of other studies.
SPARC_PADDING = 4
SPARC_MAX_HZ = 10.0
SPARC_MIN_SHARE = 0.05

# A rise and fall of speed within a movement counts as a separate sub-movement when
# its peak rises above the dips on either side by this share of the movement's
# highest speed, and by at least the stop speed (which jitter does not reach), and
# comes at least this long after the previous peak. Counting the peaks of the speed
# follows Rohrer et al. 2002 (J Neurosci 22:8297); the tenth of the peak is this
# software's own choice. 0.15 s is a little under one period of the low-pass filter's cut-off
# (SETTLING_S, 0.17 s); the filter leaves little that repeats faster than that.
SUBMOVEMENT_SHARE = 0.1
SUBMOVEMENT_APART_S = 0.15

# Sample entropy (Richman and Moorman 2000, Am J Physiol 278:H2039) of the speed
# curve: how often two stretches of the curve that match for ENTROPY_M samples still
# match one sample later, where "match" means within ENTROPY_R times the curve's
# standard deviation at every sample. These are the usual values. The curve is the
# one the timeline draws, at CURVE_HZ samples per second. The value depends on that
# rate and on the low-pass filter, so it is compared only between results of this
# software.
ENTROPY_M = 2
ENTROPY_R = 0.2
# With fewer samples of the speed curve than this, too few stretches match for the
# count to mean anything (10**m to 20**m samples are suggested for such measures, as
# cited by Richman and Moorman; 300 is within that for m = 2, and is 10 s).
ENTROPY_MIN_SAMPLES = 300

# The jerk summed for the log dimensionless jerk contains the hand's own jerk and that of tracking jitter. Because
# jitter is differentiated three times, it dominates jerk much sooner than it dominates speed. When jitter makes up the
# first share of the sum or more, the value is an estimate; from the second share on it is unreliable. Simulated reaches
# of 25 cm with 1.5 mm of jitter per axis: one made in 0.6 s gave -6.7 where -5.7 was right (two thirds of the sum was
# jitter), one made in 1.5 s gave -10.8, and one made in 3 s gave -12 to -14 (all but a hundredth of the sum was
# jitter). The jitter's part grows with the fifth power of a movement's duration, so without this rule a slow hand
# would look like an uneven one.
JERK_FROM_JITTER_ESTIMATED = 0.1
JERK_FROM_JITTER_UNRELIABLE = 0.5

# How fast movements must be, as a multiple of the stop speed, to be measured. The
# slow first and last part of a movement cannot be distinguished from jitter, so a
# slow movement reads shorter than it was. In simulated even reaches with 1.5 mm of
# jitter per axis, movement time read within 3% when the peak speed was 8 times
# the stop speed, 8% short at 6 times, 14% short at 4 times and 29% short at 3
# times; the smoothness value was unchanged down to 6 times, 0.06 lower at 4 times
# and 0.4 lower at 3 times. Reaches that slow down gradually lose more: with the
# peak a third of the way through, 10 to 15% of the time at 9 times the stop speed.
# Values read between the two ends of a movement are less sensitive: at 4 times the
# stop speed the peak speed read 6% high and the distance 1 to 3% short; at 2.5
# times, 9 to 16% high and 11 to 14% short, and a curved path 14% straighter than
# it was. The height reached changed by 3 mm at most at any speed.
#
# Measures that depend on where a movement starts and ends are estimated below the
# first value and unreliable below the second. For measures taken between its ends,
# the same applies with the second and third values. The speed compared is the
# median peak speed of the movements used. If the hand was never still, its lowest
# observed speed is used in place of the stop speed, and both kinds of measure are
# estimates at best, however fast the movements were.
CLEAR_OF_STOP = 8.0
BARELY_CLEAR_OF_STOP = 4.0
HARDLY_CLEAR_OF_STOP = 2.5

# With fewer values than this, the median and quartiles depend on one or two of them.
FEW = 5
# Events are loosely timed when each may have happened earlier or later than its
# stated time by more than this share of the time from one event to the next. The
# two ends of one interval can then change its length by a fifth.
LOOSE_TIMING_SHARE = 0.1

# The events that complete one item of each test, with the label and description of
# the time from one to the next. Event kinds are defined in ue_assess.model.Event.
CYCLES = {
    "9HPT": {"insert": ("Time per peg placed", "one peg going into its hole to the next one going in"),
             "remove": ("Time per peg removed", "one peg coming out of its hole to the next one coming out")},
    "FDT": {"turn": ("Time per peg turned", "one peg being put back turned over to the next")},
    "BBT": {"transfer": ("Time per block", "one block being carried over the partition to the next")},
}
# Tests done in one place. In the Functional Dexterity Test the hand stays over the
# board and turns each peg where it stands. From one peg to the next the wrist moved
# 2 to 6 cm in the demo recording, and it ended 1 to 4 cm from where it began, after
# 6 to 20 cm of path, while a peg was being turned. Travel cannot be separated from
# handling there, so no movement is measured.
IN_PLACE = {"FDT": "In this test the hand stays over the board and turns each peg where it stands. It does not travel from one"
                   " place to another, so there are no movements to measure."}
# Wrist, then the joints of the middle finger out to its tip: the hand's length.
MIDDLE_FINGER = (WRIST, 9, 10, 11, MIDDLE_TIP)

A_MOVEMENT = "movement (as defined under Movement time)"
OVER_MOVEMENTS = " The value is the median over the movements that could be measured, shown with the interquartile range."
OVER_CYCLES = " The value is the median over cycles, shown with the interquartile range."
# Label, group, unit and definition of each measure, in the order the app lists
# them. The definitions name the wrist and the usual stop speed. A value's reasons
# say when the center of the palm or a higher stop speed was used instead.
MEASURES = {
    "movement_time": ("Movement time", "Timing", "s", (
        "How long one movement of the hand takes. A movement is one travel of the wrist from one place on the table to"
        " the next; the places are the points where its path, seen from above, turns back by at least"
        f" {100 * TURN_BACK_M:.0f} cm. The movement starts when the wrist gets going: at the last moment, before it had"
        f" covered a quarter of the distance, at which its speed was at its lowest below {STOP_SPEED_M_S} m/s or, if it"
        " was never that slow, at the last dip of its speed below a third of the movement's highest speed. It ends when"
        " the wrist comes to rest, in the same sense, within the last quarter of the distance. Speed is taken from the"
        f" wrist's position after a {CUTOFF_HZ:.0f} Hz low-pass filter." + OVER_MOVEMENTS)),
    "movement_distance": ("Distance per movement", "Movement", "cm", (
        f"Straight distance between the points where a {A_MOVEMENT} starts and ends. Peak speed and movement time grow"
        " with it, so it tells whether two recordings asked the same of the hand." + OVER_MOVEMENTS)),
    "dwell_time": ("Handling time between movements", "Timing", "s", (
        f"Time from the end of one {A_MOVEMENT} to the start of the next, while the hand is handling something rather"
        " than traveling; zero when one movement runs straight into the next. The value is the median over all pairs"
        " of movements that followed one another directly, shown with the interquartile range.")),
    "handling_share": ("Share of time spent handling", "Timing", "%", (
        "Of the time taken by movements and the handling between them, the share that was handling. Counted over every"
        f" {A_MOVEMENT} that directly followed, or was followed by, another.")),
    "peak_speed": ("Peak speed", "Movement", "m/s", f"The highest speed the wrist reaches in a {A_MOVEMENT}." + OVER_MOVEMENTS),
    "time_to_peak_speed": ("Time to peak speed", "Movement", "%", (
        f"How far into a {A_MOVEMENT} the wrist reaches its highest speed, as a percentage of the movement's duration."
        + OVER_MOVEMENTS)),
    "smoothness_sparc": ("Smoothness (SPARC)", "Movement", "", (
        f"Spectral arc length of the speed of the wrist during a {A_MOVEMENT}, after Balasubramanian and others (2015)."
        " One even rise and fall of speed gives about -1.4, and every further change of speed makes the number more"
        " negative. The measure is meant for movements that begin and end at rest: an even movement that runs into the"
        " next while still at a fifth of its peak speed reads about 0.15 lower." + OVER_MOVEMENTS)),
    "smoothness_ldlj": ("Smoothness (log dimensionless jerk)", "Movement", "", (
        f"How evenly the wrist's speed changes during a {A_MOVEMENT}: the negative logarithm of the squared jerk (rate of change"
        " of acceleration) summed over the movement and made independent of its size and duration by the factor duration cubed"
        " over peak speed squared (Balasubramanian and others 2015). One even rise and fall of speed gives about -5.3; a more"
        " negative number is a less even movement. It reacts more strongly than SPARC to tracking jitter and to where the"
        " movement is taken to start and end: jitter makes it more negative, the more so the longer a movement lasts, and the"
        " value says when most of what it sums is jitter." + OVER_MOVEMENTS)),
    "submovements": ("Sub-movements per movement", "Movement", "", (
        f"How many separate rises and falls of speed a {A_MOVEMENT} is made of: the number of peaks of the wrist's speed that"
        f" stand out from the dips beside them by at least {100 * SUBMOVEMENT_SHARE:.0f}% of the movement's highest speed (and by"
        f" at least {STOP_SPEED_M_S} m/s) and lie at least {SUBMOVEMENT_APART_S} s apart. A movement made in one go has one."
        + OVER_MOVEMENTS)),
    "path_directness": ("Path directness", "Movement", "", (
        f"Straight distance between the two ends of a {A_MOVEMENT} divided by the length of the path the wrist took"
        f" between them, the path being measured in straight steps of {100 * PATH_STEP_M:.0f} cm; 1 is a straight"
        " line." + OVER_MOVEMENTS)),
    "path_planarity": ("Path planarity (out-of-plane deviation)", "Movement", "mm", (
        f"How far the path of the wrist in a {A_MOVEMENT} strays from one flat plane: the root-mean-square distance of the path"
        " from the plane that fits it best. 0 is a path that lies in one plane, as a straight line or a single arc does."
        + OVER_MOVEMENTS)),
    "hand_height": ("Height above the table", "Movement", "cm", (
        f"The highest point above the table that the wrist reaches during a {A_MOVEMENT}." + OVER_MOVEMENTS)),
    "movements_with_pause": ("Movements with a pause", "Movement", "%", (
        "Share of movements (as defined under Movement time) in which the wrist stood still on the way, more than a"
        f" quarter of the way from either place: slower than {STOP_SPEED_M_S} m/s for at least {MIN_PAUSE_S} s, a"
        f" stop lasting until the speed exceeds {RESTART_FACTOR:.0f} times that.")),
    "workspace_length": ("Workspace used, length", "Movement", "cm", (
        "How far the wrist ranged over the table along the direction in which it ranged most: the distance between the"
        " 2.5th and the 97.5th percentile of its positions during the analyzed time.")),
    "workspace_width": ("Workspace used, width", "Movement", "cm", (
        "How far the wrist ranged over the table at right angles to the direction in which it ranged most: the distance"
        " between the 2.5th and the 97.5th percentile of its positions during the analyzed time.")),
    "speed_entropy": ("Irregularity of speed (sample entropy)", "Movement", "", (
        f"Sample entropy of the wrist's speed over the analyzed time, with m = {ENTROPY_M} and r = {ENTROPY_R} times the standard"
        f" deviation of the speed, the speed being sampled {CURVE_HZ:.0f} times per second after a {CUTOFF_HZ:.0f} Hz low-pass"
        " filter: how seldom a stretch of the speed curve that resembles another goes on resembling it. 0 is a speed that"
        " repeats itself exactly; the number grows as the speed becomes less predictable. It depends on the sampling rate and"
        " the filter, so it is compared only with values from this software.")),
    "opening_max": ("Widest thumb-to-index opening", "Hand opening", "mm", (
        "The largest distance between the tips of thumb and index finger in each cycle, a cycle being the time from one"
        " completed peg or block to the next. Only moments at which both cameras located both fingertips are used,"
        f" and the distance is passed through a {CUTOFF_HZ:.0f} Hz low-pass filter first." + OVER_CYCLES)),
    "opening_max_relative": ("Widest opening relative to hand length", "Hand opening", "%", (
        "The widest thumb-to-index opening per cycle as a percentage of the hand's own length, measured in the same"
        " recording along the bones from the wrist to the tip of the middle finger." + OVER_CYCLES)),
    "tracked_share": ("Hand tracked", "Tracking", "%", (
        "Share of the analyzed time during which the position of the wrist was known well enough to measure its"
        " movement. The analyzed time runs from the start to the end of the test or, where those are not known, from"
        " the first to the last moment the wrist was followed.")),
}
# The measures taken from each single movement, and all measures that need movements to exist.
PER_MOVEMENT = ("movement_time", "movement_distance", "peak_speed", "time_to_peak_speed", "smoothness_sparc", "smoothness_ldlj", "submovements",
                "path_directness", "path_planarity", "hand_height")
FROM_MOVEMENTS = (*PER_MOVEMENT, "dwell_time", "handling_share", "movements_with_pause")
# How much slow movements distort a measure (see CLEAR_OF_STOP) depends on whether
# it is read from the two ends of a movement or from what lies between them. The
# height reached depends on neither.
FROM_ENDS = ("movement_time", "time_to_peak_speed", "smoothness_sparc", "smoothness_ldlj", "dwell_time", "handling_share")
FROM_BETWEEN = ("movement_distance", "peak_speed", "submovements", "path_directness", "path_planarity", "movements_with_pause")
# Decimal places kept per unit: one more than the measures' precision, so rounding
# adds no error of its own.
DECIMALS = {"s": 3, "m/s": 3, "%": 1, "mm": 1, "cm": 1, "deg": 1, "": 2}
# Shown on the first screen, at most four per test: the times per item, then how
# long the hand's travels and its handling took. The share of time spent handling
# is shown instead of the handling time. When a test mixes long and short handling
# (pegs going in, pegs coming out), the median handling time falls between the two
# and shifts with how many of each there are; the share does not. A test done in
# one place has no travels, so the opening of the fingers is shown instead.
HEADLINE = {
    "9HPT": ("cycle_time_insert", "cycle_time_remove", "movement_time", "handling_share"),
    "BBT": ("cycle_time_transfer", "movement_time", "handling_share", "peak_speed"),
    "FDT": ("cycle_time_turn", "opening_max"),
    None: ("movement_time", "handling_share", "peak_speed"),
}

Summary = tuple[Value, int | None, tuple[float, float] | None]  # value, number of items, interquartile range


@dataclass
class Track:
    """One point of the hand, cleaned and put on a regular time grid."""

    time: np.ndarray  # (N,) seconds, 1 / ANALYSIS_HZ apart
    position: np.ndarray  # (N, 3) meters in the table frame, NaN where not tracked
    speed: np.ndarray  # (N,) m/s, NaN where not tracked
    stretches: list[tuple[int, int]]  # first and last index of each continuous stretch
    jitter_speed: float  # speed in m/s that tracking jitter alone gives a hand at rest
    jitter_jerk: float = 0.0  # jerk in m/s³ that it gives (root mean square), by the same estimate
    acceleration: np.ndarray | None = None  # (N,) m/s², size of the change of velocity, NaN where not tracked
    jerk: np.ndarray | None = None  # (N,) m/s³, size of the change of acceleration, NaN where not tracked

    @property
    def stop_speed(self) -> float:
        """Speed below which the hand counts as stopped in this recording."""
        return max(STOP_SPEED_M_S, JITTER_MARGIN * self.jitter_speed)

    def followed_share(self, first: float, last: float) -> float:
        """Share of the time from ``first`` to ``last`` in which the point was followed."""
        during = (self.time >= first) & (self.time <= last)
        return float(np.isfinite(self.speed[during]).mean()) if during.any() else 0.0

    def stillest_speed(self) -> float:
        """Speed of the point when it was at its stillest, in m/s.

        The lowest root-mean-square speed over any span of MIN_PAUSE_S in which it was
        followed. This is the speed a resting hand shows in this recording, if the
        hand ever rested.
        """
        span = np.ones(round(MIN_PAUSE_S * ANALYSIS_HZ) + 1)
        return min(float(np.sqrt(np.convolve(self.speed[a:b + 1] ** 2, span / len(span), "valid").min())) for a, b in self.stretches)


@dataclass
class Movement:
    """One travel of the hand from one place on the table to another."""

    start: int  # index into the track at which the hand got going
    end: int  # index at which it stopped, or first slowed down, at the other end
    leg: int  # which piece of path between turning points it is, counted along its stretch
    pauses: list[tuple[int, int]]  # first and last index of each stop on the way


@dataclass
class Trust:
    """How far a value can be trusted, and the reasons a clinician is shown.

    The reason that decides the status comes first, because the app shows an
    unreliable or unavailable value with only its first reason.
    """

    status: str = MEASURED
    reasons: list[str] = field(default_factory=list)

    def but(self, status: str, reason: str) -> "Trust":
        """A copy with one more limitation added."""
        if worst(self.status, status) != self.status:
            return Trust(status, [reason, *self.reasons])
        return Trust(self.status, [*self.reasons, reason])

    def limited_by(self, other: "Trust") -> "Trust":
        """A copy that is also limited by everything that limits ``other``."""
        if worst(self.status, other.status) != self.status:
            return Trust(other.status, [*other.reasons, *self.reasons])
        return Trust(self.status, [*self.reasons, *other.reasons])


# ---------------------------------------------------------------------------
# The path of the hand
# ---------------------------------------------------------------------------


def sampling_rate(time: np.ndarray) -> float:
    """Samples per second of a regular timeline."""
    return 1.0 / float(np.median(np.diff(time)))


def lowpass(values: np.ndarray, rate_hz: float) -> np.ndarray:
    """Low-pass filter along the first axis without shifting anything in time."""
    # A second-order Butterworth filter is run forward and then backward. Two
    # passes attenuate twice, so each is designed for a higher frequency to leave
    # the -3 dB point of the pair at CUTOFF_HZ (Winter's correction). The correction
    # is applied on the warped frequency scale the digital filter is designed on;
    # applied to the frequency itself it leaves the cut-off at 6.1 Hz for 60 samples
    # per second but at 6.4 Hz for 30.
    warped = np.tan(np.pi * CUTOFF_HZ / rate_hz) / (2**0.5 - 1) ** 0.25
    sos = butter(2, rate_hz / np.pi * np.arctan(warped), fs=rate_hz, output="sos")
    return sosfiltfilt(sos, values, axis=0, padlen=min(len(values) - 1, round(SETTLING_S * rate_hz)))


def continuous_stretches(time: np.ndarray, seen: np.ndarray) -> list[tuple[int, int]]:
    """First and last sample of every stretch in which a point was followed.

    A stretch begins and ends on a sample that was seen and has no run of unseen
    samples longer than MAX_BRIDGE_S, the gap the skeleton itself bridges. Stretches
    too short for the filter to settle are left out.
    """
    known = np.nonzero(seen)[0]
    if len(known) == 0:
        return []
    breaks = np.nonzero(np.diff(time[known]) > MAX_BRIDGE_S)[0]
    firsts = np.concatenate([known[:1], known[breaks + 1]])
    lasts = np.concatenate([known[breaks], known[-1:]])
    return [(int(a), int(b)) for a, b in zip(firsts, lasts) if time[b] - time[a] >= 2.0 * SETTLING_S]


def smooth(time: np.ndarray, values: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """Filtered values (T, ...) at the original sample times, NaN outside the stretches.

    Unseen samples inside a stretch are first replaced by straight lines between
    their seen neighbors.
    """
    out = np.full(values.shape, np.nan)
    rate = sampling_rate(time)
    for a, b in continuous_stretches(time, seen):
        t, ok = time[a:b + 1], seen[a:b + 1]
        columns = values[a:b + 1].reshape(len(t), -1)
        bridged = np.column_stack([np.interp(t, t[ok], column[ok]) for column in columns.T])
        out[a:b + 1] = lowpass(bridged, rate).reshape(values[a:b + 1].shape)
    return out


def follow(time: np.ndarray, xyz: np.ndarray, seen: np.ndarray) -> Track:
    """Turn the positions of one point (T, 3) into a filtered path and its speed.

    ``time`` must be regular, as a skeleton's timeline is. Speed is the derivative of
    a cubic spline through the filtered samples, evaluated on the analysis grid. A
    spline is used instead of differences between neighboring samples because those
    read the peak speed of a fast reach recorded at 30 frames per second 2% too low.
    """
    grid = time[0] + np.arange(int((time[-1] - time[0]) * ANALYSIS_HZ) + 1) / ANALYSIS_HZ
    position = np.full((len(grid), 3), np.nan)
    speed, acceleration, jerk = (np.full(len(grid), np.nan) for _ in range(3))
    filtered = smooth(time, xyz, seen)
    stretches = []
    for a, b in continuous_stretches(time, seen):
        path = CubicSpline(time[a:b + 1], filtered[a:b + 1])
        inside = np.nonzero((grid >= time[a]) & (grid <= time[b]))[0]
        position[inside] = path(grid[inside])
        speed[inside] = np.linalg.norm(path(grid[inside], 1), axis=1)
        # The spline's second derivative runs straight from sample to sample and its
        # third jumps at each, so the jerk is taken from differences of the second
        # over the analysis grid, which is finer than the samples.
        change = path(grid[inside], 2)
        acceleration[inside] = np.linalg.norm(change, axis=1)
        jerk[inside] = np.linalg.norm(np.gradient(change, 1.0 / ANALYSIS_HZ, axis=0), axis=1) if len(inside) > 1 else np.nan
        stretches.append((int(inside[0]), int(inside[-1])))
    used = seen & np.isfinite(filtered).all(axis=1)
    jitter = jitter_speed(xyz[used] - filtered[used], sampling_rate(time))
    return Track(grid, position, speed, stretches, jitter, jitter * jerk_per_speed_of_jitter(sampling_rate(time)), acceleration, jerk)


def jitter_speed(removed: np.ndarray, rate_hz: float) -> float:
    """Speed that tracking jitter alone would give a hand at rest, in m/s.

    ``removed`` (K, 3) is what the filter took out of the seen samples: the part of
    the jitter above the cut-off. Its typical size gives the jitter per sample, and
    the response of the filter and the differentiation to a single displaced sample
    shows how much of that jitter ends up in the speed. This assumes jitter is
    equally strong at all frequencies. In the demo recordings it was nearly twice as
    strong just above the cut-off (6 to 9 Hz) as on average above it, so the result
    is on the low side; JITTER_MARGIN allows for that. Zero when nothing was seen.
    """
    if len(removed) == 0:
        return 0.0
    # Median-based size per axis: a few large jumps should not set the level.
    removed_size = 1.4826 * np.median(np.abs(removed - np.median(removed, axis=0)), axis=0)
    instants = np.arange(round(10.0 * SETTLING_S * rate_hz)) / rate_hz
    displaced = np.zeros(len(instants))
    displaced[len(instants) // 2] = 1.0
    kept = lowpass(displaced, rate_hz)
    share_removed = np.sqrt(((displaced - kept) ** 2).sum())
    speed_per_meter = np.sqrt((CubicSpline(instants, kept)(instants, 1) ** 2).sum())
    return float(speed_per_meter * np.linalg.norm(removed_size / share_removed))


def jerk_per_speed_of_jitter(rate_hz: float) -> float:
    """Jerk (m/s³, root mean square) that tracking jitter produces per m/s of speed it produces (``jitter_speed``),
    at a given sampling rate.

    Both follow from the response of the filter and the differentiation to one
    displaced sample, computed the way ``follow`` computes speed and jerk. If jitter
    is equally strong at all frequencies, their ratio does not depend on its size.
    """
    instants = np.arange(round(10.0 * SETTLING_S * rate_hz)) / rate_hz
    displaced = np.zeros(len(instants))
    displaced[len(instants) // 2] = 1.0
    response = CubicSpline(instants, lowpass(displaced, rate_hz))
    fine = np.arange(instants[0], instants[-1], 1.0 / ANALYSIS_HZ)
    jerk = np.gradient(response(fine, 2), 1.0 / ANALYSIS_HZ)
    # Summed over the samples of the recording: the fine grid holds ANALYSIS_HZ / rate_hz points for each.
    return float(np.sqrt((jerk**2).sum() * rate_hz / ANALYSIS_HZ) / np.sqrt((response(instants, 1) ** 2).sum()))


# ---------------------------------------------------------------------------
# Movements
# ---------------------------------------------------------------------------


def turning_points(xy: np.ndarray) -> list[int]:
    """Indices at which a path over the table (N, 2) turns back.

    The hand has turned back once it is TURN_BACK_M closer to some point it passed
    earlier than its farthest distance from that point since. The turning point is
    where it was farthest from that earlier point. The test uses points all along
    the current movement's path (LOOK_BACK_STEP_M apart), not only its starting
    point: a hand that came in from the patient's lap and then shuttles between dish
    and board stays at almost the same distance from where it came in.

    Only a turn sharper than a right angle brings the hand back toward where it
    has been. A hand that continues at an angle, as from its resting place to the
    first peg and on to the board, has not turned back.
    """
    turns: list[int] = []
    passed = np.array([0])  # earlier points of the current movement, LOOK_BACK_STEP_M apart or more
    reach = np.zeros(len(xy))  # farthest the hand has been from each of them since passing it
    where = np.arange(len(xy))  # and the index at which it was that far
    k = 1
    while k < len(xy):
        now = np.linalg.norm(xy[passed] - xy[k], axis=1)
        farther = now > reach[passed]
        reach[passed[farther]] = now[farther]
        where[passed[farther]] = k
        came_back = reach[passed] - now
        j = int(np.argmax(came_back))
        if came_back[j] >= TURN_BACK_M:
            turn = int(where[passed[j]])
            turns.append(turn)
            # The next movement begins at the turning point, so the samples since
            # then are processed again from there.
            passed, k = np.array([turn]), turn
            reach[turn:] = 0.0
        elif now.min() >= LOOK_BACK_STEP_M:
            passed = np.append(passed, k)
        k += 1
    return turns


def stops(speed: np.ndarray, stop_speed: float) -> list[tuple[int, int]]:
    """Stops of at least MIN_PAUSE_S in a speed profile, as (first, last) index.

    A stop begins when the speed falls below ``stop_speed`` and is over once it
    exceeds RESTART_FACTOR times that. Between the two thresholds the hand keeps its
    current state, so jitter around one threshold cannot split a stop into several.
    """
    found = []
    first = last = None
    for k, value in enumerate(speed):
        if value < stop_speed:
            first = k if first is None else first
            last = k
        elif first is not None and value > RESTART_FACTOR * stop_speed:
            found.append((first, last))
            first = None
    if first is not None:
        found.append((first, last))
    return [(a, b) for a, b in found if (b - a) / ANALYSIS_HZ >= MIN_PAUSE_S]


def settled(speed: np.ndarray, stop_speed: float, slow_speed: float) -> int:
    """Index at which the hand, followed along ``speed``, has settled.

    With ``speed`` running forward in time from the hand's arrival at a place, this
    is the end of a movement. With it running backward from the hand's departure, it
    is the start.

    A hand that stops has settled where its speed, after dropping below the stop
    speed, stops falling. The bottom of the fall is used, not the crossing of the
    stop speed, because the crossing cuts the slow first and last part off a
    movement, and cuts more the slower the movement is: an ideal reach peaking at
    0.125 m/s would lose 39% of its duration, and its smoothness would read -1.75
    instead of -1.40. (Jitter ends the fall at its first ripple, so part of that
    loss remains: see CLEAR_OF_STOP.)

    A hand that does not stop has settled in the first dip of its speed below
    ``slow_speed``, at the lowest point it reaches there before speeding up again by
    the stop speed or more (a rise that jitter does not produce). A hand that does
    neither (it keeps moving at much the same speed, or the search ends before its
    speed has risen again) has settled where its speed stops falling once it is
    within the stop speed of its overall minimum.
    """
    first = 0
    # If the search starts on a rise, as when the hand speeds up once more just
    # after arriving, the settling point lies beyond the top of that rise.
    while first + 1 < len(speed) and speed[first] >= stop_speed and speed[first + 1] > speed[first]:
        first += 1
    lowest = first
    for k in range(first, len(speed)):
        if speed[k] < stop_speed:
            return bottom_of_fall(speed, k)
        if speed[k] < speed[lowest]:
            lowest = k
        elif speed[lowest] < slow_speed and speed[k] - speed[lowest] >= stop_speed:
            return lowest
    return bottom_of_fall(speed, first + int(np.argmax(speed[first:] <= speed[lowest] + stop_speed)))


def bottom_of_fall(speed: np.ndarray, k: int) -> int:
    """Index, from ``k`` on, at which a falling speed stops falling."""
    while k + 1 < len(speed) and speed[k + 1] < speed[k]:
        k += 1
    return k


def find_movements(position: np.ndarray, speed: np.ndarray, stop_speed: float) -> tuple[list[Movement], bool, bool]:
    """Movements within one continuous stretch of the path.

    Returns the movements that were seen from beginning to end, and whether one was
    already under way at the first sample or still under way at the last.

    Turning points are found on the path as seen from above, so lifting a block
    over the partition is not mistaken for turning back. Leaving and arriving are
    judged in three dimensions, so lifting a block out of its compartment is the
    beginning of its travel. The hand has left a place when it is more than
    PLACE_SHARE of the straight distance to the next place away from it, and has
    arrived when it is within that distance of the next place. The movement starts
    where the speed settles going back in time from leaving, and ends where it
    settles after arriving (see ``settled``; a dip counts as slow below DIP_SHARE
    of the highest speed between leaving and arriving).
    """
    last = len(position) - 1
    places = [0, *turning_points(position[:, :2]), last]
    travels = []  # (leg, index of the first place, of the second, at which the hand left, at which it arrived)
    for leg, (a, b) in enumerate(zip(places[:-1], places[1:])):
        if np.linalg.norm(position[b, :2] - position[a, :2]) < TURN_BACK_M:
            continue  # the hand went nowhere, as when it rests until tracking ends
        away = np.linalg.norm(position[a:b + 1] - position[a], axis=1)
        to_go = np.linalg.norm(position[a:b + 1] - position[b], axis=1)
        near = PLACE_SHARE * away[-1]
        left = a + int(np.argmax(away > near))
        arrived = left + int(np.argmax(to_go[left - a:] < near))
        travels.append((leg, a, b, left, arrived))

    resting = stops(speed, stop_speed)
    moving = RESTART_FACTOR * stop_speed
    movements: list[Movement] = []
    ended: dict[int, int] = {}  # leg -> index at which the travel on it ended
    cut_at_start = cut_at_end = False
    for n, (leg, a, b, left, arrived) in enumerate(travels):
        # A turning point lies somewhere in the hand's stay at a place, not always
        # at its slowest moment. Each search stays on its own side of the turning
        # point, so slow handling there is not counted as travel. The search
        # continues past the turning point only if the hand is clearly moving
        # there (for example, it lifts a block before its path has turned), and
        # then only as far as the neighboring travel allows.
        goes_on = n + 1 < len(travels) and travels[n + 1][0] == leg + 1 and speed[b] > moving
        slow = DIP_SHARE * speed[left:arrived + 1].max()
        end = arrived + settled(speed[arrived:(travels[n + 1][3] if goes_on else b) + 1], stop_speed, slow)
        ended[leg] = end
        earliest = ended[leg - 1] if leg - 1 in ended and speed[a] > moving else a
        start = left - settled(speed[earliest:left + 1][::-1], stop_speed, slow)
        # The two ends of the stretch are not turning points. The path there is a
        # whole movement only if the hand was at rest where it starts and ends;
        # otherwise tracking began or ended with the movement under way.
        under_way = a == 0 and not speed[start] < stop_speed
        unfinished = b == last and not speed[end] < stop_speed
        cut_at_start, cut_at_end = cut_at_start or under_way, cut_at_end or unfinished
        if not (under_way or unfinished):
            movements.append(Movement(start, end, leg, [stop for stop in resting if start < stop[0] and stop[1] < end]))
    return movements, cut_at_start, cut_at_end


def path_length(position: np.ndarray) -> float:
    """Length in meters of a path (N, 3), measured in straight steps of PATH_STEP_M or more."""
    length, corner = 0.0, position[0]
    for point in position[1:]:
        step = float(np.linalg.norm(point - corner))
        if step >= PATH_STEP_M:
            length += step
            corner = point
    return length + float(np.linalg.norm(position[-1] - corner))


def sparc(speed: np.ndarray, rate_hz: float) -> float:
    """Spectral arc length of a speed profile (Balasubramanian et al. 2015).

    The published algorithm with its published parameters. The zero-padded magnitude
    spectrum is normalized to its maximum and followed up to the last frequency, no
    higher than SPARC_MAX_HZ, at which it is still SPARC_MIN_SHARE or more. The
    measure is the negative length of that curve with the frequency axis scaled to
    one. A single bell-shaped movement gives about -1.4 whatever its duration and size.
    """
    padded = int(2 ** (np.ceil(np.log2(len(speed))) + SPARC_PADDING))
    frequency = np.arange(padded // 2 + 1) * rate_hz / padded
    magnitude = np.abs(np.fft.rfft(speed, padded))
    magnitude = magnitude / magnitude.max()
    below = frequency <= SPARC_MAX_HZ
    frequency, magnitude = frequency[below], magnitude[below]
    last = np.nonzero(magnitude >= SPARC_MIN_SHARE)[0][-1]
    frequency, magnitude = frequency[:last + 1], magnitude[:last + 1]
    return float(-np.hypot(np.diff(frequency) / (frequency[-1] - frequency[0]), np.diff(magnitude)).sum())


def log_dimensionless_jerk(jerk: np.ndarray, peak_speed: float, rate_hz: float) -> float:
    """Log dimensionless jerk of one movement (Balasubramanian et al. 2012 and 2015; dimensionless jerk after Hogan and Sternad 2009).

    ``jerk`` (N,) is the size of the third derivative of position over the movement,
    in m/s³. Its square is summed over the movement and multiplied by the movement's
    duration cubed over its peak speed squared. The result has no unit and does not
    change when the same movement is made larger or slower. The measure is its
    negative logarithm. A minimum-jerk reach gives -ln(720 / 1.875²) = -5.32.
    """
    duration = (len(jerk) - 1) / rate_hz
    squared = jerk**2
    return float(-np.log(duration**3 / peak_speed**2 * (squared[:-1] + squared[1:]).sum() / (2.0 * rate_hz)))


def count_submovements(speed: np.ndarray, stop_speed: float) -> int:
    """How many rises and falls of speed a movement is made of (see SUBMOVEMENT_SHARE); at least one."""
    stands_out = max(SUBMOVEMENT_SHARE * float(speed.max()), stop_speed)
    # The two ends count as dips, so a single rise and fall has exactly one peak.
    peaks, _ = find_peaks(np.concatenate([[0.0], speed, [0.0]]), prominence=stands_out, distance=round(SUBMOVEMENT_APART_S * ANALYSIS_HZ))
    return max(1, len(peaks))


def off_plane(position: np.ndarray) -> np.ndarray:
    """Distance in meters of each point of a path (N, 3) from the plane that fits the path best.

    The plane passes through the centroid of the points, at right angles to the
    direction in which they spread least. A straight path lies entirely in any of
    many planes, so its distance is zero.
    """
    centered = position - position.mean(axis=0)
    return np.abs(centered @ np.linalg.svd(centered, full_matrices=False)[2][-1])


def describe(track: Track, movement: Movement) -> dict[str, float]:
    """The measures of one movement, by measure key."""
    speed = track.speed[movement.start:movement.end + 1]
    position = track.position[movement.start:movement.end + 1]
    distance = float(np.linalg.norm(position[-1] - position[0]))
    return {
        "movement_time": (movement.end - movement.start) / ANALYSIS_HZ,
        "movement_distance": 100.0 * distance,
        "peak_speed": float(speed.max()),
        "time_to_peak_speed": 100.0 * int(np.argmax(speed)) / (len(speed) - 1),
        "smoothness_sparc": sparc(speed, ANALYSIS_HZ),
        "smoothness_ldlj": log_dimensionless_jerk(track.jerk[movement.start:movement.end + 1], float(speed.max()), ANALYSIS_HZ),
        "submovements": float(count_submovements(speed, track.stop_speed)),
        "path_directness": distance / path_length(position),
        "path_planarity": 1000.0 * float(np.sqrt((off_plane(position) ** 2).mean())),
        "hand_height": 100.0 * float(position[:, 2].max()),
    }


def sample_entropy(pieces: list[np.ndarray], m: int, tolerance: float) -> float | None:
    """Sample entropy of a signal given as its continuous ``pieces`` (Richman and Moorman 2000).

    Take all pairs of stretches of ``m`` samples that stay within ``tolerance`` of
    each other at every sample, and find the share that still do one sample later.
    The result is the negative logarithm of that share. A stretch is not compared
    with itself, and no stretch runs from one piece into the next. None when no pair
    matches for ``m`` samples, or none for ``m + 1``.
    """
    held = [sliding_window_view(piece, m + 1) for piece in pieces if len(piece) > m]
    if not held:
        return None
    stretches = np.concatenate(held)
    alike = longer = 0
    # Compare a few hundred stretches at a time against all later ones, to bound memory on a long recording.
    for first in range(0, len(stretches), 256):
        block = stretches[first:first + 256]
        later = np.arange(len(stretches))[None, :] > np.arange(first, first + len(block))[:, None]
        for column in range(m):
            later &= np.abs(block[:, None, column] - stretches[None, :, column]) <= tolerance
        alike += int(later.sum())
        longer += int((later & (np.abs(block[:, None, m] - stretches[None, :, m]) <= tolerance)).sum())
    # Adding zero turns -0.0 (minus the logarithm of one, when every pair still matches) into 0.0.
    return float(-np.log(longer / alike)) + 0.0 if alike and longer else None


# ---------------------------------------------------------------------------
# What is measured, and on which hand
# ---------------------------------------------------------------------------


def tested_hand(skeleton: Skeleton3D, task: dict, review: dict) -> tuple[Hand3D | None, str | None]:
    """The hand the measures describe, and what had to be assumed to pick it.

    The choice is made by ``results.tested_hand_index``, so the measures describe the
    hand the app marks as tested: the one the detector saw working at the apparatus.
    If the detector could not say, it is a hand on the side the clinician named, or
    else any hand. If several qualify (a therapist's hand on the same side, or no
    hand recognized as the named side), the one in view longest is used, which the
    skeleton lists first, and the measures say so.
    """
    index = tested_hand_index(skeleton.hands, task, review)
    if index is None:
        return None, None
    working = task.get("working_hand_index")
    if working is None or not 0 <= working < len(skeleton.hands):
        named = [hand for hand in skeleton.hands if hand.side == review.get("hand")]
        if len(named or skeleton.hands) > 1:
            return skeleton.hands[index], ("More than one hand in view could have been the one tested; the measures describe the one of"
                                           " them that was in view longest.")
    return skeleton.hands[index], None


def trial_window(task: dict, review: dict) -> tuple[float | None, float | None]:
    """Start and end of the timed part: the clinician's entries, else the detector's."""
    trial = task.get("trial") or {}
    start, end = review.get("trial_start_s"), review.get("trial_end_s")
    return (trial.get("start") if start is None else start, trial.get("end") if end is None else end)


def joint_seen(hand: Hand3D, joint: int) -> np.ndarray:
    """(T,) True where a camera located the joint and its position is not uncertain."""
    with np.errstate(invalid="ignore"):
        certain = hand.error_mm[:, joint] <= UNCERTAIN_MM
    return np.isin(hand.state[:, joint], (ONE_VIEW, TWO_VIEWS)) & certain & np.isfinite(hand.xyz[:, joint]).all(axis=1)


def palm_seen(hand: Hand3D) -> np.ndarray:
    """(T,) True where the center of the palm is known and not uncertain.

    All five joints of the palm must have been located, because the mean of a
    changing set of joints would jump. The center is uncertain where the median of
    their five errors is, which is the rule results.tracking_runs applies to the
    palm: one poorly placed joint moves the mean of five by only a fifth of its error.
    """
    joints = list(PALM)
    located = np.isin(hand.state[:, joints], (ONE_VIEW, TWO_VIEWS)).all(axis=1) & np.isfinite(hand.xyz[:, joints]).all(axis=(1, 2))
    with np.errstate(invalid="ignore"):
        return located & (np.median(hand.error_mm[:, joints], axis=1) <= UNCERTAIN_MM)


def followed_point(time: np.ndarray, hand: Hand3D, first: float, last: float) -> tuple[str, Track, np.ndarray, np.ndarray]:
    """Choose the point of the hand to follow, and follow it.

    Returns its name, its track, where it was seen (T,) and where it was seen by two
    cameras (T,). The wrist is the usual choice in movement analysis and is not moved
    by the fingers. The center of the palm (mean of wrist and knuckles) replaces it
    only when the wrist could be followed for less than MEASURED_SHARE of the time
    from ``first`` to ``last`` and the palm for longer. The two do not give the same
    numbers: the palm also swings about the wrist, and its median peak speed in
    the demo recordings was 12% (block test) and 21% (peg test) above the wrist's.
    """
    wrist_seen = joint_seen(hand, WRIST)
    wrist = follow(time, hand.xyz[:, WRIST], wrist_seen)
    if wrist.followed_share(first, last) < MEASURED_SHARE:
        center_seen = palm_seen(hand)
        center = follow(time, hand.xyz[:, list(PALM)].mean(axis=1), center_seen)
        if center.followed_share(first, last) > wrist.followed_share(first, last):
            return "center of the palm", center, center_seen, center_seen & (hand.state[:, list(PALM)] == TWO_VIEWS).all(axis=1)
    return "wrist", wrist, wrist_seen, wrist_seen & (hand.state[:, WRIST] == TWO_VIEWS)


def hand_length(hand: Hand3D) -> float | None:
    """Length of the hand in meters, wrist to tip of the middle finger along the bones.

    Each bone is the median distance between its two joints over the moments both
    were seen by two cameras, so the result does not depend on how the fingers were
    bent. None if a bone was never seen that way.
    """
    seen = {joint: joint_seen(hand, joint) & (hand.state[:, joint] == TWO_VIEWS) for joint in MIDDLE_FINGER}
    total = 0.0
    for near, far in zip(MIDDLE_FINGER[:-1], MIDDLE_FINGER[1:]):
        both = seen[near] & seen[far]
        if not both.any():
            return None
        total += float(np.median(np.linalg.norm(hand.xyz[both, far] - hand.xyz[both, near], axis=1)))
    return total


def workspace_extent(xy: np.ndarray) -> tuple[float, float]:
    """Length and width in meters of the part of the table the hand ranged over.

    Length is measured along the direction in which the positions (N, 2) spread
    most and width at right angles to it, each between the 2.5th and the 97.5th
    percentile so that a few stray samples do not set the size. Using the hand's own
    main direction makes the result independent of how the cameras were placed.
    """
    centered = xy - xy.mean(axis=0)
    # The two directions are the eigenvectors of the positions' scatter, that of the
    # smaller spread first. They exist for any number of positions, even one.
    _, directions = np.linalg.eigh(centered.T @ centered)
    low, high = np.percentile(centered @ directions, [2.5, 97.5], axis=0)
    return float(high[1] - low[1]), float(high[0] - low[0])


# ---------------------------------------------------------------------------
# From numbers to what the app shows
# ---------------------------------------------------------------------------


def one_number(number: float | None, unit: str, trust: Trust, n: int | None = None) -> Summary:
    """A single number as a measure's value; unavailable when there is no number."""
    if number is None or not np.isfinite(number):
        return Value(None, unit, UNAVAILABLE, trust.reasons), n, None
    return Value(round(float(number), DECIMALS[unit]), unit, trust.status, trust.reasons), n, None


def median_and_range(values: list[float], unit: str, trust: Trust) -> Summary:
    """Median and interquartile range of several numbers as a measure's value."""
    if not values:
        return one_number(None, unit, trust, 0)
    low, middle, high = (round(float(q), DECIMALS[unit]) for q in np.percentile(values, [25, 50, 75]))
    return Value(middle, unit, trust.status, trust.reasons), len(values), (low, high)


def coverage(used: int, lost: dict[str, int], things: str) -> Trust:
    """Trust in a summary over ``used`` items when others could not be used.

    ``lost`` maps what went wrong ("interrupted by a gap in tracking") to the number
    of items it happened to. A reason is added only when the count lowers the
    status; the number of items a value summarizes is its ``n``, shown with it.
    """
    found = used + sum(lost.values())
    if found == 0:
        return Trust(UNAVAILABLE, [f"No {things} were found."])
    why = ", ".join(f"{count} {cause}" for cause, count in lost.items() if count)
    if used == 0:
        return Trust(UNAVAILABLE, [f"None of the {found} {things} found could be measured: {why}."])
    trust = Trust()
    if used < FEW:
        trust = trust.but(UNRELIABLE, f"With so few {things} ({used}), the value hinges on one or two of them.")
    if used < ESTIMATED_SHARE * found:
        trust = trust.but(UNRELIABLE, f"Only {used} of {found} {things} could be measured ({why}): too few for the value to stand for"
                                      " the rest.")
    elif used < MEASURED_SHARE * found:
        trust = trust.but(ESTIMATED, f"{used} of {found} {things} could be measured ({why}); those that could not may have differed"
                                     " from those that could.")
    return trust


def cycle_times(task: dict, start: float | None, end: float | None) -> tuple[list[Measure], list[tuple[float, float]]]:
    """Time between consecutive completed events, for each kind the test has.

    Returns one measure per kind and all cycles as (from, to) in seconds. An event
    that was not seen happening, only inferred, neither closes a cycle nor opens
    one: a cycle across it would span two items. An event the detector does not
    count as an item of the score (a block thrown over the partition, a carry by
    another hand) is left out altogether.
    """
    measures: list[Measure] = []
    cycles: list[tuple[float, float]] = []
    for kind, (label, what) in CYCLES.get(task.get("task"), {}).items():
        events = sorted((e for e in task.get("events") or [] if e["kind"] == kind and (e.get("evidence") or {}).get("counted", True)
                         and (start is None or e["time"] >= start) and (end is None or e["time"] <= end)), key=lambda e: e["time"])
        pairs = list(zip(events[:-1], events[1:]))
        timed = [(a, b) for a, b in pairs if INFERRED not in (a["confidence"], b["confidence"])]
        durations = [b["time"] - a["time"] for a, b in timed]
        if not pairs:
            trust = Trust(UNAVAILABLE, ["Fewer than two such events were detected, so there is no interval to time."])
        else:
            trust = coverage(len(timed), {"with an end that was not seen happening": len(pairs) - len(timed)}, "intervals")
        if timed:
            # Half the span in which an event may have happened: how far its time can be off.
            slack = float(np.median([(e["latest"] - e["earliest"]) / 2.0 for pair in timed for e in pair]))
            if slack > LOOSE_TIMING_SHARE * float(np.median(durations)):
                trust = trust.but(ESTIMATED, f"The moment of each event is known only to within about {slack:.1f} s either way,"
                                  " because the peg or block was hidden while it happened.")
        definition = f"Time from {what}. The value is the median over all pairs of consecutive events, shown with the interquartile range."
        value, n, spread = median_and_range(durations, "s", trust)
        measures.append(Measure(f"cycle_time_{kind}", label, "Timing", value, definition, n, spread))
        varying, among = variability(durations, trust, slack if timed else 0.0)
        measures.append(Measure(f"cycle_time_cv_{kind}", f"{label}: variability", "Timing", varying, VARIABILITY.format(what=what), among))
        cycles += [(a["time"], b["time"]) for a, b in timed]
    if not measures:
        why = ("No events that complete one item are defined for this test." if task.get("task")
               else "No test was recognized in this recording, so there are no events to time.")
        measures.append(Measure("cycle_time", "Time per item", "Timing", Value.missing("s", why),
                                "Time from one completed peg or block to the next."))
        measures.append(Measure("cycle_time_cv", "Time per item: variability", "Timing", Value.missing("%", why),
                                VARIABILITY.format(what="one completed peg or block to the next")))
    return measures, sorted(cycles)


VARIABILITY = ("How much the time from {what} varies within the recording: the standard deviation of those times as a percentage of"
               " their mean (coefficient of variation). 0 is every item taking equally long.")


def variability(durations: list[float], trust: Trust, slack: float) -> tuple[Value, int | None]:
    """Coefficient of variation of the cycle times in percent, as a measure's value, with the number of times used.

    ``trust`` is what limits the cycle time itself, and ``slack`` is how far, in
    seconds, the time of an event can be off in either direction. A standard
    deviation needs more values than a median to be stable, and unlike a median it
    absorbs the error of every single time. Two ends, each off by up to the slack,
    add 0.67 times the slack squared to the variance. So when the slack is half the
    standard deviation found, timing error alone adds a sixth to the variance, and
    beyond that the value says more about the timing than about the patient.
    """
    if len(durations) < 2:
        why = trust.reasons if trust.status == UNAVAILABLE else ["Fewer than two intervals were timed, so there is nothing to compare."]
        return Value(None, "%", UNAVAILABLE, why), len(durations) or None
    spread = float(np.std(durations, ddof=1))
    if spread > 0.0 and slack > 0.5 * spread:
        trust = trust.but(UNRELIABLE, f"The moment of each event is known only to within about {slack:.1f} s either way, which is as much"
                          " as the times differ from one another: the value shows the uncertainty of the timing more than the"
                          " patient's own variation.")
    value, n, _ = one_number(100.0 * spread / float(np.mean(durations)), "%", trust, len(durations))
    return value, n


def counted_cycles(task: dict, start: float | None, end: float | None) -> list[dict]:
    """One cycle for every event that counts in the score, numbered the way the score counts them.

    The events are those of the kinds in ``CYCLES`` that the detector counts and
    that lie in the timed part, in time order. Each is numbered among the events of
    its own kind, from 1: the third peg placed is cycle 3 of "insert". A cycle runs
    from the counted event before it, of whatever kind, to the event itself; the
    first runs from the start of the timed part and has no beginning ("t0" is None)
    where that start is not known. "earliest" and "latest" are the event's own: the
    span in which it could have happened.

    A cycle is "uncertain" when its number may be at the wrong place on the
    timeline: its event was only inferred, not seen happening, or the span in which
    it could have happened overlaps that of the counted event before or after it, so
    the boundary between two cycles is unknown. Loose timing of an event alone does
    not make its cycle uncertain. A peg is hidden by the fingers for 0.3 to 1 s
    while it goes into its hole, so a rule based on timing precision would mark
    nearly every cycle of a peg test and convey nothing. Loose timing is reported
    once, with the time per item.
    """
    kinds = CYCLES.get(task.get("task"), {})
    events = sorted((e for e in task.get("events") or [] if e["kind"] in kinds and (e.get("evidence") or {}).get("counted", True)
                     and (start is None or e["time"] >= start) and (end is None or e["time"] <= end)), key=lambda e: e["time"])
    cycles, numbered, before = [], dict.fromkeys(kinds, 0), start
    for k, event in enumerate(events):
        numbered[event["kind"]] += 1
        overlaps = (k > 0 and event["earliest"] < events[k - 1]["latest"]) or (k + 1 < len(events) and event["latest"] > events[k + 1]["earliest"])
        cycles.append({"n": numbered[event["kind"]], "kind": event["kind"], "t0": None if before is None else round(float(before), 3),
                       "t1": round(float(event["time"]), 3), "earliest": round(float(event["earliest"]), 3),
                       "latest": round(float(event["latest"]), 3), "site": event.get("site"),
                       "uncertain": bool(event["confidence"] == INFERRED or overlaps)})
        before = event["time"]
    return cycles


def movement_phases(track: Track, used: list[Movement], following: list[tuple[Movement, Movement]]) -> list[dict]:
    """The analyzed time as the timeline shows it, in time order: each measured movement, and the handling between two
    movements that directly followed one another.

    Everything else is left out: gaps in tracking, movements that could not be measured, and the handling on either
    side of those."""
    def at(index: int) -> float:
        return round(float(track.time[index]), 3)

    phases = [{"t0": at(m.start), "t1": at(m.end), "kind": "movement"} for m in used]
    phases += [{"t0": at(one.end), "t1": at(two.start), "kind": "handling"} for one, two in following if two.start > one.end]
    return sorted(phases, key=lambda phase: (phase["t0"], phase["t1"]))


def movements_of_the_test(track: Track, time: np.ndarray, seen: np.ndarray, by_two: np.ndarray, first: float,
                          last: float) -> tuple[list[Movement], list[tuple[Movement, Movement]], dict[str, int], int, float]:
    """The movements within the analyzed time, from ``first`` to ``last``, that can be measured.

    ``time``, ``seen`` and ``by_two`` describe the followed point sample by sample.
    Returns the movements; the pairs of movements with nothing but handling between
    them; how many movements could not be measured, by cause; how many pairs were
    lost with them; and the share of the movements that both cameras saw from start
    to end.

    A lost movement takes with it the pair it formed with the movement before it and
    the pair it formed with the one after it, so pairs are lost about twice as fast
    as movements are.
    """
    used: list[Movement] = []
    following: list[tuple[Movement, Movement]] = []
    lost = {"interrupted by a gap in tracking": 0, "tracked too poorly": 0, "too brief to measure": 0}
    lost_pairs = 0
    whole_view = 0
    cut_into_gap = False
    before_gap = False  # whether the stretch before the latest gap held a movement of the test
    for a, b in track.stretches:
        movements, cut_at_start, cut_at_end = find_movements(track.position[a:b + 1], track.speed[a:b + 1], track.stop_speed)
        shifted = [Movement(m.start + a, m.end + a, m.leg, [(p + a, q + a) for p, q in m.pauses]) for m in movements]
        inside = [m for m in shifted if first <= track.time[m.start] and track.time[m.end] <= last]
        # A movement cut off by a gap in tracking counts as one lost movement,
        # whether it is seen going into the gap, coming out of it, or both. It lay
        # between the last movement before the gap and the first one after it.
        # Tracking that begins or ends outside the analyzed time does not mean a
        # movement of the test was lost.
        if cut_into_gap or (cut_at_start and first < track.time[a] < last):
            lost["interrupted by a gap in tracking"] += 1
            lost_pairs += before_gap + bool(inside)
        cut_into_gap = cut_at_end and first < track.time[b] < last
        before_gap = bool(inside)
        previous, previous_usable = None, False
        for movement in inside:
            sampled = (time >= track.time[movement.start]) & (time <= track.time[movement.end])
            usable = False
            if (movement.end - movement.start) / ANALYSIS_HZ < SETTLING_S:
                lost["too brief to measure"] += 1
            elif seen[sampled].mean() < 0.5:
                lost["tracked too poorly"] += 1
            else:
                usable = True
                used.append(movement)
                whole_view += bool(by_two[sampled & seen].all())
            if previous is not None and movement.leg == previous.leg + 1:
                if usable and previous_usable:
                    following.append((previous, movement))
                else:
                    lost_pairs += 1
            previous, previous_usable = movement, usable
    if cut_into_gap:
        lost["interrupted by a gap in tracking"] += 1
        lost_pairs += before_gap
    return used, following, lost, lost_pairs, whole_view / max(1, len(used))


def trust_in_movements(peak_speeds: list[float], stop_speed: float, stillest_speed: float, whole_view: float,
                       general: Trust) -> dict[str, Trust]:
    """What limits each measure taken from the movements, by measure key.

    ``peak_speeds`` are those of the movements used; ``stillest_speed`` is the lowest
    speed the followed point showed; ``whole_view`` is the share of the movements
    that both cameras saw from start to end; ``general`` is what limits every
    measure of this hand.
    """
    caution = general
    if whole_view < 0.5:
        caution = caution.but(ESTIMATED, "In most of these movements the hand was seen by one camera only, part or all of the way."
                              " One camera alone places the hand less exactly than two do, and the path shows a small jump"
                              " wherever a second camera joins in or drops out.")
    if stop_speed > STOP_SPEED_M_S:
        caution = caution.but(ESTIMATED, f"Tracking was jittery in this recording, so the hand counts as stopped below"
                              f" {stop_speed:.2f} m/s here rather than {STOP_SPEED_M_S} m/s. Values can differ a little from"
                              " those of a recording with steadier tracking.")
    # A hand that never reads as still (tremor, involuntary movement, or a test done
    # without a moment's rest) has no rest speed to separate from its slow starts
    # and stops. Its lowest observed speed is then used in place of the stop speed.
    never_still = stillest_speed > stop_speed
    clear = float(np.median(peak_speeds)) / max(stop_speed, stillest_speed)
    if never_still:
        blur = "that unrest"
        slow = (f"The hand was never still in this recording: even at its stillest it moved at {stillest_speed:.2f} m/s, and its"
                f" movements peaked at typically {clear:.2g} times that.")
    else:
        blur = "tracking jitter"
        slow = (f"The movements were slow for what tracking can resolve: their peak speed was typically {clear:.2g} times the speed"
                f" below which the hand counts as stopped ({stop_speed:.2f} m/s).")
    from_ends = from_between = caution
    if clear < CLEAR_OF_STOP or never_still:
        from_ends = caution.but(UNRELIABLE if clear < BARELY_CLEAR_OF_STOP else ESTIMATED, (
            f"{slow} The slow first and last part of a movement is lost in {blur}, which makes movements read shorter and less"
            " smooth than they were."))
    if clear < BARELY_CLEAR_OF_STOP or never_still:
        from_between = caution.but(UNRELIABLE if clear < HARDLY_CLEAR_OF_STOP else ESTIMATED, (
            f"{slow} {blur.capitalize()} adds to the highest speed read from a movement, its two ends are placed too far in, and"
            " a stop on the way is hard to tell from the movement itself."))
    return {key: from_ends if key in FROM_ENDS else from_between if key in FROM_BETWEEN else caution for key in FROM_MOVEMENTS}


def movement_summaries(track: Track, time: np.ndarray, seen: np.ndarray, by_two: np.ndarray, first: float, last: float,
                       general: Trust) -> tuple[dict[str, Summary], list[Movement], list[tuple[Movement, Movement]]]:
    """Every summary over movements, the movements used, and the pairs of movements with nothing but handling
    between them.

    ``time``, ``seen`` and ``by_two`` describe the followed point sample by sample;
    ``first`` and ``last`` bound the analyzed time.
    """
    used, following, lost, lost_pairs, whole_view = movements_of_the_test(track, time, seen, by_two, first, last)
    described = [describe(track, movement) for movement in used]
    limits = dict.fromkeys(FROM_MOVEMENTS, general)
    if used:
        limits = trust_in_movements([d["peak_speed"] for d in described], track.stop_speed, track.stillest_speed(), whole_view, general)
        limits["smoothness_ldlj"] = jerk_of_the_hand(track, used, limits["smoothness_ldlj"])
    counted = coverage(len(used), lost, "movements")
    paired = coverage(len(following), {"lost with a movement that could not be measured": lost_pairs},
                      "pairs of movements that followed one another directly")

    summaries = {key: median_and_range([d[key] for d in described], MEASURES[key][2], counted.limited_by(limits[key]))
                 for key in PER_MOVEMENT}
    with_pause = 100.0 * np.mean([bool(m.pauses) for m in used]) if used else None
    summaries["movements_with_pause"] = one_number(with_pause, "%", counted.limited_by(limits["movements_with_pause"]), len(used))

    dwells = [(two.start - one.end) / ANALYSIS_HZ for one, two in following]
    traveling = sum(m.end - m.start for m in {id(m): m for pair in following for m in pair}.values()) / ANALYSIS_HZ
    share = 100.0 * sum(dwells) / (sum(dwells) + traveling) if following else None
    summaries["dwell_time"] = median_and_range(dwells, "s", paired.limited_by(limits["dwell_time"]))
    summaries["handling_share"] = one_number(share, "%", paired.limited_by(limits["handling_share"]), len(following))
    return summaries, used, following


def jerk_of_the_hand(track: Track, used: list[Movement], trust: Trust) -> Trust:
    """Trust in the log dimensionless jerk of the movements ``used``, given how much of their summed jerk tracking
    jitter alone would produce (see JERK_FROM_JITTER_ESTIMATED). ``trust`` is what limits the value otherwise."""
    shares = []
    for movement in used:
        squared = track.jerk[movement.start:movement.end + 1] ** 2
        summed = float((squared[:-1] + squared[1:]).sum()) / (2.0 * ANALYSIS_HZ)
        from_jitter = track.jitter_jerk**2 * (movement.end - movement.start) / ANALYSIS_HZ
        shares.append(min(1.0, from_jitter / summed) if summed > 0.0 else 1.0)
    share = float(np.median(shares))
    if share < JERK_FROM_JITTER_ESTIMATED:
        return trust
    return trust.but(UNRELIABLE if share >= JERK_FROM_JITTER_UNRELIABLE else ESTIMATED, (
        f"About {100 * share:.0f}% of the jerk summed in a typical one of these movements is what tracking jitter alone gives, going by"
        " what the low-pass filter removed from the positions; the rest is the hand's own. Jitter makes this value more negative,"
        " and the more so the longer a movement lasts, so a slow movement reads as less even than it was. Smoothness (SPARC) is"
        " far less affected."))


def workspace_summaries(track: Track, first: float, last: float, point: str, general: Trust) -> dict[str, Summary]:
    """Share of the analyzed time the point was followed, and how far it ranged in that time."""
    share = track.followed_share(first, last)
    ranging = general
    if share < ESTIMATED_SHARE:
        ranging = ranging.but(UNRELIABLE, f"The {point} was followed for only {100 * share:.0f}% of the analyzed time; where it went"
                              " the rest of the time is not known.")
    elif share < MEASURED_SHARE:
        ranging = ranging.but(ESTIMATED, f"The {point} was followed for {100 * share:.0f}% of the analyzed time; where it went the"
                              " rest of the time is not included.")
    followed = (track.time >= first) & (track.time <= last) & np.isfinite(track.speed)
    length, width = workspace_extent(track.position[followed, :2])
    return {
        "tracked_share": one_number(100.0 * share, "%", general),
        "workspace_length": one_number(100.0 * length, "cm", ranging),
        "workspace_width": one_number(100.0 * width, "cm", ranging),
        "speed_entropy": speed_entropy(track, first, last, ranging),
    }


def speed_entropy(track: Track, first: float, last: float, ranging: Trust) -> Summary:
    """Sample entropy of the followed point's speed over the analyzed time (see ENTROPY_M), as a measure's value.

    ``ranging`` is what limits a value taken over the whole of the analyzed time.
    """
    every = round(ANALYSIS_HZ / CURVE_HZ)
    pieces = []
    for a, b in track.stretches:
        at = np.arange(a, b + 1, every)
        pieces.append(track.speed[at[(track.time[at] >= first) & (track.time[at] <= last)]])
    samples = sum(len(piece) for piece in pieces)
    if samples < ENTROPY_MIN_SAMPLES:
        return Value.missing("", f"The speed was followed for {samples / CURVE_HZ:.0f} s of the analyzed time; sample entropy needs at"
                             f" least {ENTROPY_MIN_SAMPLES / CURVE_HZ:.0f} s."), None, None
    entropy = sample_entropy(pieces, ENTROPY_M, ENTROPY_R * float(np.std(np.concatenate(pieces))))
    if entropy is None:
        return Value.missing("", "No two stretches of the speed curve were alike, so its sample entropy is not defined."), None, None
    trust = ranging
    if track.stop_speed > STOP_SPEED_M_S:
        trust = trust.but(ESTIMATED, "Tracking was jittery in this recording, and jitter makes the speed less regular than the hand's"
                          " own movement was.")
    return one_number(entropy, "", trust)


def opening_summaries(hand: Hand3D, time: np.ndarray, cycles: list[tuple[float, float]], general: Trust) -> tuple[dict[str, Summary], str]:
    """Widest thumb-to-index opening per cycle, in millimeters and relative to hand length.

    Also returns the sentence stating the hand's length when the relative opening
    uses it, and an empty string otherwise.
    """
    tips_seen = np.all([joint_seen(hand, tip) & (hand.state[:, tip] == TWO_VIEWS) for tip in (THUMB_TIP, INDEX_TIP)], axis=0)
    opening = smooth(time, np.linalg.norm(hand.xyz[:, THUMB_TIP] - hand.xyz[:, INDEX_TIP], axis=1), tips_seen)
    widest, unseen = [], 0
    read = np.zeros(len(time), bool)  # the moments the openings were read from
    for start, end in cycles:
        during = (time >= start) & (time <= end)
        usable = during & tips_seen & np.isfinite(opening)
        # The widest opening of a cycle cannot be read off a cycle in which the
        # fingertips were mostly out of sight.
        if usable.sum() > 0.5 * during.sum():
            widest.append(1000.0 * float(opening[usable].max()))
            read |= usable
        else:
            unseen += 1
    if not (hand.state == TWO_VIEWS).any():
        # One camera places a fingertip along its line of sight by depth alone, which
        # is too coarse for the distance between two fingertips.
        trust = Trust(UNAVAILABLE, ["The hand was located by one camera only in this recording. The distance between two fingertips is"
                                    " measured only where two cameras locate both."])
    elif cycles:
        trust = coverage(len(widest), {"in which both cameras located the two fingertips for less than half the time": unseen}, "cycles")
    else:
        trust = Trust(UNAVAILABLE, ["No two consecutive events of the test were detected, so there are no cycles to read the opening in."])
    # A camera whose view of a joint is blocked still reports where its detector
    # guesses the joint is. The skeleton keeps such a joint and marks it.
    if widest and hand.occluded[read][:, [THUMB_TIP, INDEX_TIP]].any(axis=1).mean() > 0.5:
        trust = trust.but(ESTIMATED, "At most of the moments used, one of the two fingertips was hidden from one of the cameras, behind"
                          " the hand or the apparatus, and that camera could only guess where it was.")
    trust = trust.limited_by(general)
    length_m = hand_length(hand)
    relative, length = trust, ""
    if widest and length_m is None:
        relative = Trust(UNAVAILABLE, ["The length of the hand could not be measured: a joint of the middle finger was never seen"
                                       " by both cameras."])
    elif widest:
        length = f"The hand measured {1000 * length_m:.0f} mm in this recording."
    return {
        "opening_max": median_and_range(widest, "mm", trust),
        "opening_max_relative": median_and_range([w / (10.0 * length_m) for w in widest] if length_m else [], "%", relative),
    }, length


@dataclass
class Followed:
    """The tested hand as the measures followed it. The timeline's curves are drawn from this (``ue_assess.curves``)."""

    hand: Hand3D
    point: str  # the point of the hand that was followed: "wrist" or "center of the palm"
    track: Track
    seen: np.ndarray  # (T,) where the point was seen, on the skeleton's timeline
    by_two: np.ndarray  # (T,) where two cameras saw it
    first: float  # the analyzed time, seconds
    last: float
    general: Trust  # what limits every value of this hand
    along_path: Trust  # and what limits those taken from the path of the followed point
    used: list[Movement]  # the movements that were measured
    following: list[tuple[Movement, Movement]]  # the pairs of them with nothing but handling in between


def hand_summaries(time: np.ndarray, hand: Hand3D | None, assumption: str | None, start: float | None, end: float | None,
                   cycles: list[tuple[float, float]], in_place: str | None) -> tuple[dict[str, Summary], Followed | str, dict[str, dict]]:
    """Every measure taken from the hand's path, the hand as it was followed, and extra fields for some measures.

    ``in_place`` is the sentence that says why the test has no movements to measure,
    or None for a test in which the hand travels. If the hand could not be followed,
    the second item is the reason instead. The third item maps a measure key to the
    ``point`` of the hand its value was taken from and the ``detail`` it depends on,
    which fill the ``Measure`` fields of the same names.
    """

    def nothing(reason: str) -> tuple[dict[str, Summary], str, dict[str, dict]]:
        return {key: (Value.missing(unit, reason), None, None) for key, (_, _, unit, _) in MEASURES.items()}, reason, {}

    if hand is None:
        return nothing("No hand was found in this recording.")
    if len(time) < 2 or sampling_rate(time) < MIN_RATE_HZ:
        return nothing(f"The hand's position is known fewer than {MIN_RATE_HZ:.0f} times per second in this recording,"
                       " too few to measure how it moves.")
    in_view = time[hand.present]
    if len(in_view) == 0:
        return nothing("The hand was not located at any time in this recording.")
    point, track, seen, by_two = followed_point(time, hand, in_view[0] if start is None else start, in_view[-1] if end is None else end)
    followed = track.time[np.isfinite(track.speed)]
    if len(followed) == 0:
        return nothing(f"The {point} was never followed for long enough at a stretch to measure how it moves.")
    # Without a start or an end of the test, the analyzed time runs from the first to
    # the last moment the point was followed.
    first = followed[0] if start is None else start
    last = followed[-1] if end is None else end
    if track.followed_share(first, last) == 0.0:
        return nothing(f"The {point} was not followed at any time during the test.")

    general = Trust()  # what limits every measure of this hand
    if assumption:
        general = general.but(ESTIMATED, assumption)
    if start is None or end is None:
        general = general.but(ESTIMATED, f"The {'start and end' if start is None and end is None else 'start' if start is None else 'end'}"
                              " of the test could not be taken from the recording, so the time the hand was followed was"
                              " analyzed instead. This can include movements that were not part of the test.")
    along_path = general  # and what limits those taken from the path of the followed point
    if point != "wrist":
        along_path = general.but(ESTIMATED, f"The wrist was poorly tracked, so the {point} was followed instead. It moves more than"
                                 " the wrist does, so these values are not compared with those of recordings in which the wrist"
                                 " was followed.")
    if in_place:
        summaries = {key: (Value.missing(MEASURES[key][2], in_place), None, None) for key in FROM_MOVEMENTS}
        used: list[Movement] = []
        following: list[tuple[Movement, Movement]] = []
    else:
        summaries, used, following = movement_summaries(track, time, seen, by_two, first, last, along_path)
    taken_along_path = workspace_summaries(track, first, last, point, along_path)
    summaries.update(taken_along_path)
    openings, length = opening_summaries(hand, time, cycles, general)
    summaries.update(openings)
    fields = {key: {"point": point} for key in (*taken_along_path, *([] if in_place else FROM_MOVEMENTS))}
    if length:
        fields["opening_max_relative"] = {"detail": length}
    return summaries, Followed(hand, point, track, seen, by_two, first, last, general, along_path, used, following), fields


def analyze(skeleton: Skeleton3D, task: dict | None, review: dict) -> tuple[list[Measure], Followed | str, list[dict]]:
    """Movement measures of the tested hand, the hand as it was followed (or the reason it could not be), and the
    cycles the score counts. ``task`` and ``review`` are the same as for ``compute``."""
    task = task or {}
    test = task.get("task")
    start, end = trial_window(task, review)
    measures, cycles = cycle_times(task, start, end)
    hand, assumption = tested_hand(skeleton, task, review)
    summaries, followed, fields = hand_summaries(skeleton.time, hand, assumption, start, end, cycles, IN_PLACE.get(test))
    for key, (label, group, _, definition) in MEASURES.items():
        value, n, spread = summaries[key]
        measures.append(Measure(key, label, group, value, definition, n, spread, **fields.get(key, {})))
    for measure in measures:
        measure.headline = measure.key in HEADLINE.get(test, HEADLINE[None])
    return measures, followed, counted_cycles(task, start, end)


def compute(skeleton: Skeleton3D, task: dict | None, review: dict) -> dict:
    """Movement measures of the tested hand, and what the timeline shows of its movements.

    ``task`` is the content of task.json (None, or with ``"task": None``, when no test
    was recognized) and ``review`` what the clinician entered. Returns::

        {"measures": [Measure.to_dict(), ...],   every measure, always; one that could not be computed says why
         "curves": {"speed": ..., "units": ...}, the speed of the followed point and the movements measured
         "cycles": [...],                        ``counted_cycles``
         "phases": [...]}                        ``movement_phases``

    The other curves of the timeline, and the joint angles, are added when the
    result is assembled (``ue_assess.curves``): the wrist's angles need the depth
    images, which this function does not see.
    """
    measures, followed, cycles = analyze(skeleton, task, review)
    curves, phases = {}, []
    if isinstance(followed, Followed):
        track, every = followed.track, round(ANALYSIS_HZ / CURVE_HZ)
        curves = {
            "speed": {"t0": round(float(track.time[0]), 4), "dt": every / ANALYSIS_HZ,
                      "values": [round(float(v), 4) if np.isfinite(v) else None for v in track.speed[::every]]},
            "units": [[round(float(track.time[m.start]), 3), round(float(track.time[m.end]), 3)] for m in followed.used],
        }
        phases = movement_phases(track, followed.used, followed.following)
    return {"measures": [measure.to_dict() for measure in measures], "curves": curves, "cycles": cycles, "phases": phases}
