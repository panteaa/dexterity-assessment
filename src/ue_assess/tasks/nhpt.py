"""Nine-Hole Peg Test: find the board, read its nine holes, time the trial.

The patient takes nine pegs, one at a time, from a dish, puts them into nine holes
in any order, then takes them out one at a time and returns them to the dish. The
score is the time from the first touch of the first peg to the last peg landing in
the dish.

How the test is read
--------------------
*The board.* The table's height map is searched for a flat raised slab. On its top,
each camera's flattened view is searched for dark round spots that lie on a 3 x 3
square lattice. Nothing else about the board is assumed. Its height, hole size and
hole spacing are measured, because makes differ: the standard board has 7 mm holes
32 mm apart, the wooden board of the demo recording 10 mm holes 45 mm apart.

*A hole.* Each camera has two signs of what is in a hole. An empty hole is a dark
disc on the paler board in the color picture. A peg in a hole hides the stretch of
board behind it, and the depth sensor sees something there that is higher than the
board beside it. Each camera reads each hole as one of three states:

* empty: it sees the disc, or its depth sensor sees bare board where the peg would be;
* filled: its depth sensor sees the peg, or the disc is gone and the sensor sees
  bare board around the hole;
* cannot tell: a hand or a sleeve is in the way, a peg in a nearer hole may be in
  the way, or the board is not where it was last seen.

Whether a depth sensor sees the pegs at all is established for each recording:
pegs as thick as the demo board's show clearly, pegs as thin as the standard's
may not. A sensor's "no peg here" is believed only if that sensor does see the
pegs. Where one camera cannot tell, the other camera's reading is used. Where the
two contradict each other, the hole is "cannot tell".

*The board moves.* Patients push it. Between consecutive readings, the turn and
shift are searched for that put the most holes on the dark discs now seen. If the
discs fit the board about where it is, it is left there. The same discs would also
fit holes one spacing over, but a board does not jump that far between two
readings. If the discs show that the board has moved, the nearest pose is taken
that needs no more than one peg to have gone in or come out in between. When discs
appear where no hole is expected and none can be followed, the grid is searched for
again, and the holes read "cannot tell" until it is found.

*Events.* A peg going in or coming out is a hole changing state. A state counts
once it has been read twice in a row; a single reading is a misreading. The event's
time span runs from the last moment the old state was seen to the first moment the
new one was seen with the hand away. A peg is in when the fingers that brought it
leave it, and out when its hole is seen open. If the hole was hidden while that
happened, the hand's arrival at or departure from the hole places the time inside
the span. If the hand does not show either, the event is reported as inferred, with
its span only.

A peg does not move on its own. A hole that seems to lose its peg and get it back
(or the reverse) while nothing is within reach of it was misread, as happens when a
camera is knocked. Those readings are discarded, provided the episode lasted no
longer than a knocked camera shakes.

The cameras cannot distinguish a peg held in a hole from fingers lying low over it.
So while a hand is within reach, a "filled" reading is kept separate (it does not
close an event's time span), and a hole that was filled only while the hand was at
it is reported as an inferred event and flagged. One case can be resolved. A hand
moves one peg at a time, so if a hole reads filled only under a hand whose
fingertips are at that moment putting a peg into another hole, or pulling one out,
it holds no second peg, and the reading is discarded.

Pegs are counted by holes. A board has nine, and each hole counts one peg put in
and one taken out, however many times something was seen happening at it. The
insertion that counts is the one after which the peg stayed. The removal that
counts is the last removal of a peg that was seen seated. The other events are
listed with ``evidence["counted"]`` False: a peg pushed into the mouth of its hole
and lifted out before it was seated, a peg taken out and put back, fingers lying
over a hole that was already emptied.

*The trial.* The dish is wherever the working hand goes between holes. A recording
may hold several attempts (a demonstration, a practice run, the timed trial, a peg
put in and taken out again afterward). An attempt ends when the board is empty
again and the hand has gone back to the dish.

The hand that is at the holes most often in an attempt is taken to be the
patient's. A peg event in that attempt is listed but not counted if it was made by
a hand that plainly belongs to another person (``made_by``), such as an examiner
who helped, while the patient's hand was tracked away from the peg. The attempt
that is scored is the last one in which all nine pegs went in and came out without
such help, or else the one that got furthest (``scored_attempt``). The peg events
of the other attempts are listed with ``evidence["counted"]`` False.

If the clinician set the start or the end of the timed part, the stretch between
the two is scored instead, whichever attempts it covers, and the hand at the holes
most often in that stretch is the patient's. If the hand taken as the patient's is
the larger of the two, the clinician is asked who did the test
(``tasks.who_did_the_test``), and every scored value is an estimate.

The scored attempt starts when the fingertips first get down to the pegs at the
dish. This holds even if that peg is dropped or put back and the first peg to reach
a hole is fetched later, because the test's clock starts with the first touch.

It ends when the hand that brought the last peg back lets go of it. That is when,
after coming down over the dish, its fingertips rise from where they stayed, or the
hand leaves the dish at that height. Sometimes this is not seen: the fingertips
stayed above the other pegs, the hand went away and came back, it took along the
first peg of another attempt, or it was lost from sight while down at the pegs. The
end is then taken at the moment the hand came down, which is about when a peg
dropped from above leaves the fingers.

How far the dish reaches is known only from where the hand turned for pegs. If the
hand does not come over the dish, the start or the end is taken at the edge of the
dish, and the score says so. For the same reason the first touch is also looked for
on the hand's way in, a little beyond the dish's reach (but not where a hand lay
waiting beside the dish). The start and the end are also found again with the dish
taken a little smaller and a little larger, and the result reports any that moves
by half a second or more.

A peg lying in a pile of pegs cannot be distinguished from the pile. The moment it
lands is therefore taken from the hand, and the time the hand spends over the dish
is reported as the span in which the peg was let go. A peg dropped from above lands
at the start of that span. A peg that is put down and straightened comes to rest
later. The cameras cannot distinguish the two.

*How far the score can be trusted.* It is measured when two cameras saw the hand
at the dish at both ends, and the hand fixed both moments to within half a second.

It is estimated when it depends on an assumption, which the result states: the
hand lingered at the pegs, only one camera saw it there, it came only to the edge
of the dish, the moment shifts with how far the dish is taken to reach, or a peg
was never seen in its hole with the hand away.

It is unreliable, and the result asks for a check in the video, when the cameras
had to choose between moments they could not distinguish: fingertips at the pegs on
several occasions before the first peg went in, a hand that was not followed
between the board and the dish, or a last peg carried off the apparatus before it
came back.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ue_assess.geometry.triangulate import closest_point_to_rays
from ue_assess.model import CONFIRMED, ESTIMATED, INFERRED, MEASURED, SINGLE, UNRELIABLE, Event, TaskResult, Trial, Value, site_number
from ue_assess.numeric import missing_is_fine
from ue_assess.pose.fuse import TWO_VIEWS, Skeleton3D
from ue_assess.pose.hand_models import FINGERTIPS, PALM
from ue_assess.tasks import (AFTER_END, ANOTHER_PERSON, ASK_WHO, BEFORE_START, BY_ANOTHER_PERSON, OTHER_ATTEMPT, bears_on, check, made_by,
                             who_did_the_test)
from ue_assess.tasks.scene import Region, TableScene

N_HOLES = 9  # the protocol's number; a board with another count is not this test

# -- finding the board --------------------------------------------------------

# Cell size of the height map that is searched for the board. A board is tens of
# cells across at this size, which is also the default for TableScene's maps.
MAP_CELL_M = 0.004
# How thick a board can be. The standard's holes are 13 mm deep, so no board is
# thinner. The lower limit also keeps the search clear of the bare table, whose
# height varies by up to 11 mm in the maps of the demo recordings.
BOARD_HEIGHT_RANGE_M = (0.013, 0.08)
# Cells within this of a common height count as one flat top. The depth readings on
# the demo board's top scatter by 2 mm (standard deviation) with either camera.
PLATEAU_BAND_M = 0.005
# Smallest top worth searching: a 3 x 3 grid at the closest plausible spacing with
# a rim around it is about 6 cm square.
BOARD_MIN_AREA_M2 = 0.004
# Loose ranges around the known makes: holes of 7 mm (standard) to 10 mm (wooden
# board), 32 mm to 45 mm apart.
HOLE_DIAMETER_RANGE_M = (0.004, 0.016)
HOLE_PITCH_RANGE_M = (0.02, 0.06)
# The flattened view that is searched for holes is sampled finer than a camera
# pixel's footprint on the table (1 mm or more), so nothing the camera resolved is
# lost. The view is then smoothed over 1 mm to remove resampling grain.
SEARCH_CELL_M = 0.0005
SEARCH_SMOOTHING_M = 0.001
# How many instants, spread over the recording, are tried for a clear view of the
# board. The board is found at the instant showing the most empty holes.
SEARCH_INSTANTS = 9
# A camera needs this long after its first frame to settle: in the demo recording
# the depth image of one camera is half empty for its first 0.3 s, and its colors
# are off for longer. The board is not searched for in that time.
CAMERA_SETTLING_S = 0.5
# A spot belongs to a lattice node when it is within this fraction of the spacing
# of it. Fitted lattices in the demo recording miss their holes by 1 %.
LATTICE_TOLERANCE = 0.15
# The grid is accepted only with at least this many spots on a lattice, covering
# all three rows and columns.
MIN_HOLES_SEEN = 6
# Holes lie in the board's top. The point where two cameras' lines of sight to a
# dark spot meet must therefore be at the height the depth sensors measure for the
# top, to within this. On the demo board the two heights differ by 2.5 mm (the
# cameras' relative pose is good to about 5 mm). The dark tops of pegs standing on a
# block meet centimeters above it.
SAME_SURFACE_M = 0.012

# -- reading a hole -----------------------------------------------------------

# The view around the holes is resampled so that a hole radius spans this many
# cells: enough to distinguish a disc from a streak, no finer than the cameras resolve.
CELLS_PER_RADIUS = 4.0
# A hole is compared with the board around it: the mean brightness inside 0.75 of
# its radius against a ring from 1.4 to 2.2 radii. The gap between the two keeps
# the hole's blurred edge out of both.
DISC_PART, RING_INNER, RING_OUTER = 0.75, 1.4, 2.2
# A dark disc counts as the open hole at 0.75 of the contrast that hole had when it
# was found empty, and as absent below 0.3. In the demo recording, open holes in
# plain view read 0.9 to 1.15 (both cameras, through exposure and white-balance
# drift) and plugged ones 0. The crescent of hole that shows beside a seated peg
# reads up to 0.6, and a hole partly covered by a peg tip or a finger can read
# anything. Between the two limits a disc is not used.
SEEN_EMPTY, SEEN_FILLED = 0.75, 0.3
# From one reading to the next, the open holes are searched for within this many
# hole spacings of where they were, and through a turn of the board of up to
# MAX_FOLLOW_TURN_RAD. In the demo no hole moved by more than 0.08 of the spacing
# between two readings a tenth of a second apart, and the board turned by 1.6
# degrees at most. The limits are much wider, for a board that is pushed harder.
# A board that moved further is searched for again (RELOCATE_PITCHES).
FOLLOW_PITCHES = 1.0
MAX_FOLLOW_TURN_RAD = np.radians(15.0)
# The pose is kept while every disc lies within this fraction of a hole's radius of
# where the pose puts a hole. Otherwise a new pose is fitted to the discs that do.
# In the demo, 99 in 100 discs of open holes in plain view lay within 0.43 of the
# radius of where the pose put their hole. A disc farther out has been pulled aside
# by something over part of its hole, such as a peg tip at the mouth of the hole.
# It still shows where its hole is, to within the hole's radius, but the board is
# not fitted to it.
FOLLOWED_WITHIN = 0.5
# A board that is pushed or knocked moves by a fraction of a hole spacing from one
# reading to the next (by 0.08 of the spacing at most in the demo). A pose that
# moves the board by less than a quarter of the spacing explains the discs with the
# board staying about where it is. Any other pose that puts holes on the same discs
# needs the board to have jumped at least three times as far.
STAYS_WITHIN_PITCHES = 0.25
# The turn of the board is re-measured only from holes that are spread widely
# enough. The sum of their squared distances from their centroid must reach that of
# two holes two spacings apart, or of four holes in a square (2 squared spacings;
# the limit is slightly lower to allow for scatter in the measured positions). A
# peg tip entering a hole pulls the center of its disc aside by about 2 mm. Between
# two neighboring holes that reads as a turn of 2.5 degrees, which puts the far
# corner of the grid half a hole out (this happened in the demo at 15.0 s). With
# the required spread it reads as 1.3 degrees at most.
TURN_SPREAD_PITCHES2 = 1.9
# A hole-like disc this close to a hole but not on it means the board has moved.
# Every point inside the grid is within 0.71 of the spacing of some hole, so no
# displaced hole inside the grid goes unnoticed.
STRAY_PITCHES = 0.75
# When the board has moved away from the expected holes, the grid is searched for
# within this many spacings of where it was. A board knocked further is reported
# as lost.
RELOCATE_PITCHES = 2.0
# No known make has pegs that stick out of the board by more than this (19 mm for
# the standard peg, 3 cm on the wooden board of the demo). Used as an upper bound
# for what a peg can hide, and to distinguish a peg from a hand above it by height.
PEG_MAX_ABOVE_BOARD_M = 0.04
# A peg hides a hole from a camera when the hole's center lies within this many
# hole radii of the stretch of board the peg covers. A peg is at most as thick as a
# hole, so within two radii some of the hole's disc is covered. The extra half
# radius allows for error in the hole positions.
HIDDEN_WITHIN_RADII = 2.5
# A peg whose tip is at a hole is held by fingers no farther from the hole than
# this: the longest peg (about 5 cm) plus a fingertip.
HELD_PEG_REACH_M = 0.06
# A depth reading this far above the board top is something on or over the board,
# not the board. This is six times the scatter of the readings on the demo board's
# top (2 mm), and more than a peg lying flat, so neither is mistaken for a hand.
RAISED_M = 0.012
# A depth reading this far above the board top is not the board top: three times
# the scatter of the readings there (2 mm).
ABOVE_BOARD_M = 0.006
# The shortest peg of the known makes, the standard's, sticks 19 mm out of its
# board (32 mm long, in a hole 13 mm deep).
PEG_MIN_ABOVE_BOARD_M = 0.019
# A peg is in a hole when this share of the depth readings on the stretch of board
# it would hide lie above the board. A peg as thick as its hole covers the whole
# stretch, or half of it when the hole is a radius away from its assumed position.
# The stretch counts as bare board only when the share is below COVERED_SHARE. In
# between, the sensor cannot tell.
PEG_SHARE = 0.5
# Depth images smear the edge of a thin object sideways by about two depth pixels,
# 3 to 5 mm at the working distances of 0.6 to 0.9 m.
DEPTH_BLEED_M = 0.005
# A hole's surroundings count as covered when this share of the depth readings
# there show something that is neither board nor the hole's own peg. A fingertip
# over a hole takes up several times that; with no hand at the board, no reading
# around any hole counted as cover for one of the demo's cameras.
COVERED_SHARE = 0.1
# The depth sensor is not used for a hole's surroundings when less than this share
# of the pixels that look at them gave a reading.
MIN_DEPTH_SHARE = 0.25
# A camera's frame is used for an instant only if it was taken within this long of
# it. Across a longer gap (dropped frames) that camera gives no reading.
MAX_FRAME_GAP_S = 0.05

# -- from readings to events --------------------------------------------------

# The board is read ten times a second throughout, and at every camera frame
# around each change. Ten a second cannot miss a state that lasts MIN_STATE_S.
READ_STEP_S = 0.1
# How far either side of a change every frame is read.
CLOSE_READING_S = 0.25
# A peg cannot go into a hole and be out again, or the reverse, in less time than
# this; a shorter "state" is a misreading and is dropped. (The quickest in-and-out
# in the demo, by a healthy adult who did not let go, took 0.9 s.)
MIN_STATE_S = 0.2
# A camera has witnessed a state when it read it at least this many times.
WITNESS_READINGS = 2
# The hole was "watched while it changed" when the old and the new state were read
# within this of each other.
WATCHED_CHANGE_S = 0.1
# A hole that could not be read for longer than this may have had a peg put in and
# taken out again unseen: the quickest in-and-out measured took 0.9 s.
BLIND_GAP_S = 1.0
# A hole that seems to change and change back with nothing within reach of it counts
# as misread only if the episode lasted at most this long, from the last reading
# before it to the first after. A camera that is knocked shakes for a moment, and
# holes can read wrong while it does. A peg that is put into its hole and let go
# stays there for longer than that. Over a longer stretch, a peg may have been put
# in and taken out by a hand that was not seen.
MISREAD_MAX_S = 1.5
# The patient counts as still at work when a hand was at the board or over the
# dish within this long of the recording's end.
STILL_AT_WORK_S = 1.0
# A hand coming down over the dish has stopped when descending by one more peg's
# thickness takes this many times as long as it did at the hand's quickest. Over the
# nine returns to the dish in the demo, it took at most twice as long while the hand
# was still on its way, and six times as long or forever once it had stopped. At the
# four returns checked by eye, the moment found this way lay within 0.07 s of the
# peg visibly leaving the fingers.
ARRIVAL_SLOWDOWN = 4.0
# A fingertip that touches a peg rests on it for longer than a camera frame or two.
# A height at which the fingertips are seen for less than this long (two samples in
# a row at 30 a second, four at 60) is a tracking error. In a one-camera recording,
# where fingertips are placed by the depth sensor alone, a single sample can lie
# far below both its neighbors. With the demo's two cameras no sample lay more
# than a centimeter below both.
LOW_HELD_S = 0.05
# Where a hand that brought the last peg back puts it down (``lift_off``) is the
# lowest height its fingertips held for this long after coming down. A shorter dip is
# a fingertip pressed between pegs for a moment, or noise in a camera's depth reading
# of a fingertip. The value is a convention of this software. The end found depends
# on it where fingertips resting on top of the pile were about as high as the hand
# hovered afterward.
STAYED_S = 0.2
# After coming down, a hand may rise again before it reaches the height where it
# stayed. If it rose by more than this many peg thicknesses (``lift_off``), it went
# away from the pegs and came back, and what it did with the peg in between is not
# seen. A hand that stays at the pegs rises less on its way down. The same limit
# catches a hand that hovered while one fingertip's depth reading drifted lower. The
# value is a convention of this software.
CAME_BACK_PEGS = 3.0
# Fingertips that stayed more than this many peg thicknesses above the level where
# they reached the pegs earlier in the attempt were above the pile. A hand there may
# hold a peg upright on the pile, or press one down onto it, and let go as it comes up.
# Or it may drop the peg at any moment before. The two cases cannot be distinguished.
# Fingertips that stayed lower are taken to have put the peg down among the others.
# The value is a convention of this software.
ABOVE_PEGS = 4.0
# The start or the end of the test counts as seen when the hand fixes it to within
# this. The score's error is then far smaller than the test's own repeatability:
# two tries by the same child differ by seconds (in unilateral spastic cerebral palsy
# the minimal detectable change is reported as 4 s for the non-affected hand and 12 s
# for the affected one; Mendoza-Sánchez et al., Eur J Pediatr 2022).
SCORE_TOLERANCE_S = 0.5
# A moment that the cameras leave uncertain by more than this is known less well
# than a person can read it off the video, and a time that depends on it is
# unreliable. The value is a convention of this software.
OPEN_SPAN_S = 2.0
# The dish's reach is set by the farthest place where the hand turned for pegs
# (``find_dish``), and is known only roughly. Recomputed from the same trips
# resampled with replacement, it varied by 4.3 mm (standard deviation) in the demo.
# The start and the end are found again with the dish this much smaller and larger
# (the larger dish no wider than the halfway mark to the board), and a moment that
# shifts with it does not count as fixed.
DISH_MARGIN_M = 0.005
# The first peg may lie beyond the farthest place where the hand turned for the
# others, because the trip for it is not among those places (``find_dish``).
# Fingertips that get down to the pegs on the hand's way in are accepted as being at
# the pegs up to this far beyond the dish's reach. That is three times the margin by
# which the reach is taken to be uncertain (DISH_MARGIN_M). Farther out, a hand lying
# low on the table, such as one waiting beside the dish for the test to begin, is not
# at the pegs.
PEGS_BEYOND_REACH_M = 0.015

# What the clinician is asked to check in the video when the start or the end
# depends on a choice between moments the cameras could not distinguish.
CHECK_MOMENT = {"start": "Please check that the test had begun then.", "end": "Please check that the last peg was back then."}

# Why no peg event is confirmed with one camera. A note and each peg count use the
# same words, so that the reason is shown once where both appear.
ONE_CAMERA = "Only one camera saw the board, so no peg event could be confirmed by a second view."

EMPTY, FILLED, UNKNOWN = "empty", "filled", "cannot tell"
# Why a peg event of the scored attempt is not counted (``one_per_hole``): its hole
# already has a counted event of that kind, or the peg went back into the hole and stayed.
SAME_HOLE = "each hole counts one peg put in and one taken out"
PUT_BACK = "the peg was put back into its hole"
# Codes for one reading of one hole. HELD is "filled, but something that could be
# holding a peg was within reach", which is weaker evidence that the peg is seated.
_UNKNOWN, _EMPTY, _FILLED, _HELD = 0, 1, 2, 3


# ---------------------------------------------------------------------------
# Geometry that needs no recording
# ---------------------------------------------------------------------------


def fit_grid(points: np.ndarray, pitch_range: tuple[float, float] = HOLE_PITCH_RANGE_M,
             tolerance: float = LATTICE_TOLERANCE) -> dict | None:
    """Find the 3 x 3 square lattice that the most of the given 2D points lie on.

    Every pair of points at a plausible spacing is tried as two neighboring holes.
    The pair fixes a lattice, and each of the 3 x 3 windows containing the pair is
    scored by how many of its nodes have a point on them. Returns None if no window
    holds four points. Otherwise returns a dict with

    ``grid``   (9, 2) node positions, row-major along the lattice's own axes,
               refined by least squares on the points found
    ``seen``   (9,) which nodes have a point
    ``pitch``  the spacing
    ``rms``    RMS distance of the points from their nodes
    ``extra``  how many further lattice nodes outside the window have a point (a
               board with more than nine holes in a grid is not this test's)
    """
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    best, best_key = None, (0, 0.0)
    for a in range(len(points)):
        step = points - points[a]
        length = np.linalg.norm(step, axis=1)
        for b in np.nonzero((length >= pitch_range[0]) & (length <= pitch_range[1]))[0]:
            along = step[b] / length[b]
            across = np.array([-along[1], along[0]])
            position = np.stack([step @ along, step @ across], axis=1) / length[b]
            node = np.round(position).astype(int)
            miss = np.linalg.norm(position - node, axis=1)
            on_lattice = miss < tolerance
            # Point a is node (0, 0) and point b node (1, 0), so the window's first
            # row is -1 or 0 and its first column -2, -1 or 0.
            for row0 in (-1, 0):
                for col0 in (-2, -1, 0):
                    inside = (on_lattice & (node[:, 0] >= row0) & (node[:, 0] <= row0 + 2)
                              & (node[:, 1] >= col0) & (node[:, 1] <= col0 + 2))
                    cells: dict[tuple[int, int], int] = {}
                    for k in np.nonzero(inside)[0]:
                        cell = (int(node[k, 0] - row0), int(node[k, 1] - col0))
                        if cell not in cells or miss[k] < miss[cells[cell]]:
                            cells[cell] = int(k)
                    key = (len(cells), -float(np.mean([miss[k] for k in cells.values()])))
                    if key > best_key:
                        outside = {tuple(n) for n in node[on_lattice & ~inside]}
                        best_key, best = key, (cells, len(outside))
    if best is None or len(best[0]) < 4:
        return None
    cells, extra = best
    index = np.array(list(cells), dtype=float)
    found = points[list(cells.values())]
    # Least squares for origin o and axis a in  point(i, j) = o + i a + j perp(a).
    design = np.zeros((2 * len(index), 4))
    design[0::2, 0] = design[1::2, 1] = 1.0
    design[0::2, 2], design[0::2, 3] = index[:, 0], -index[:, 1]
    design[1::2, 2], design[1::2, 3] = index[:, 1], index[:, 0]
    o_x, o_y, a_x, a_y = np.linalg.lstsq(design, found.reshape(-1), rcond=None)[0]
    origin, axis = np.array([o_x, o_y]), np.array([a_x, a_y])
    perp = np.array([-axis[1], axis[0]])
    grid = np.array([origin + i * axis + j * perp for i in range(3) for j in range(3)])
    flat = (3 * index[:, 0] + index[:, 1]).astype(int)
    seen = np.zeros(N_HOLES, dtype=bool)
    seen[flat] = True
    return {"grid": grid, "seen": seen, "pitch": float(np.linalg.norm(axis)),
            "rms": float(np.sqrt(np.mean(np.sum((grid[flat] - found) ** 2, axis=1)))), "extra": extra}


def spans_grid(seen: np.ndarray) -> bool:
    """Whether the holes seen fix the position of the 3 x 3 window.

    Two full rows alone do not show on which side of them the third row is, so
    some hole must have been seen in every row and in every column.
    """
    seen = np.asarray(seen, dtype=bool).reshape(3, 3)
    return bool(seen.any(axis=0).all() and seen.any(axis=1).all())


def world_order(grid: np.ndarray) -> np.ndarray:
    """Indices that put a row-major 3 x 3 grid into a fixed order in the world.

    Holes 0 to 8 run in rows along the lattice axis nearer to world x, toward
    larger x, and within a row toward larger y. The order has no clinical meaning,
    because pegs may go in any order. It only has to be the same for every camera
    and the same every time the board lies the same way.
    """
    grid = np.asarray(grid, dtype=float).reshape(3, 3, 2)
    index = np.arange(N_HOLES).reshape(3, 3)
    if abs((grid[1, 0] - grid[0, 0])[0]) < abs((grid[0, 1] - grid[0, 0])[0]):
        grid, index = grid.transpose(1, 0, 2), index.T
    if (grid[2, 0] - grid[0, 0])[0] < 0:
        grid, index = grid[::-1], index[::-1]
    if (grid[0, 2] - grid[0, 0])[1] < 0:
        grid, index = grid[:, ::-1], index[:, ::-1]
    return index.reshape(-1)


def disc_response(gray: np.ndarray, radius_cells: float = CELLS_PER_RADIUS) -> np.ndarray:
    """How much darker a hole-sized disc is than the ring of board around it.

    Evaluated at every cell of a flattened gray view, as a fraction of the ring's
    brightness. Because it is a ratio, a change of exposure, or a shadow that
    covers both the hole and the ring, leaves it unchanged.
    """
    half = int(np.ceil(RING_OUTER * radius_cells))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    distance = np.hypot(xx, yy)
    disc = (distance <= DISC_PART * radius_cells).astype(np.float32)
    ring = ((distance >= RING_INNER * radius_cells) & (distance <= RING_OUTER * radius_cells)).astype(np.float32)
    gray = gray.astype(np.float32)
    inside = cv2.filter2D(gray, -1, disc / disc.sum(), borderType=cv2.BORDER_REPLICATE)
    around = cv2.filter2D(gray, -1, ring / ring.sum(), borderType=cv2.BORDER_REPLICATE)
    return (around - inside) / np.maximum(around, 1.0)


def round_peaks(response: np.ndarray, level: float, radius_cells: float = CELLS_PER_RADIUS) -> np.ndarray:
    """Round local maxima of a disc response: (n, 3) column, row and height.

    A hole produces a round peak. The shaded side of an upright peg, a finger's shadow
    or an engraved line produces a ridge. Ridges are rejected by requiring that the
    response has dropped below half the peak everywhere on a circle of 1.5 hole
    radii around it. Column and row are refined to a fraction of a cell from the
    response either side of the peak, because the board's turn is worked out from
    these positions.
    """
    size = 2 * int(round(radius_cells)) + 1
    local_max = cv2.dilate(response, np.ones((size, size), np.uint8))
    rows, cols = np.nonzero((response >= local_max) & (response >= level))
    angle = np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False)
    d_row, d_col = 1.5 * radius_cells * np.sin(angle), 1.5 * radius_cells * np.cos(angle)
    peaks = []
    for row, col in zip(rows, cols):
        around_rows, around_cols = np.round(row + d_row).astype(int), np.round(col + d_col).astype(int)
        if (around_rows.min() < 0 or around_cols.min() < 0
                or around_rows.max() >= response.shape[0] or around_cols.max() >= response.shape[1]):
            continue  # too close to the edge of the view to judge its shape
        if response[around_rows, around_cols].max() >= 0.5 * response[row, col]:
            continue
        # Vertex of the parabola through the peak and its two neighbors, per axis.
        center = response[row, col]
        bend_col = response[row, col - 1] - 2.0 * center + response[row, col + 1]
        bend_row = response[row - 1, col] - 2.0 * center + response[row + 1, col]
        shift_col = 0.5 * (response[row, col - 1] - response[row, col + 1]) / bend_col if bend_col < 0 else 0.0
        shift_row = 0.5 * (response[row - 1, col] - response[row + 1, col]) / bend_row if bend_row < 0 else 0.0
        peaks.append((col + shift_col, row + shift_row, center))
    return np.array(peaks, dtype=float).reshape(-1, 3)


def _rotation(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s], [s, c]])


@dataclass(frozen=True)
class Pose:
    """Where the board is relative to where it was found: a turn about the middle
    of the hole grid followed by a shift, both in the plane of the table."""

    angle: float = 0.0
    shift: tuple[float, float] = (0.0, 0.0)

    def apply(self, relative: np.ndarray) -> np.ndarray:
        """Move points given relative to the grid's middle. The result is relative to it too."""
        return np.asarray(relative, dtype=float) @ _rotation(self.angle).T + np.asarray(self.shift)


def fit_pose(source: np.ndarray, target: np.ndarray) -> Pose:
    """The turn and shift that best carry ``source`` points onto ``target``."""
    center_s, center_t = source.mean(axis=0), target.mean(axis=0)
    covariance = (source - center_s).T @ (target - center_t)
    angle = float(np.arctan2(covariance[0, 1] - covariance[1, 0], covariance[0, 0] + covariance[1, 1]))
    shift = center_t - _rotation(angle) @ center_s
    return Pose(angle, (float(shift[0]), float(shift[1])))


def follow_board(pose: Pose, holes: list[np.ndarray], discs: list[np.ndarray], pitch: float, radius: float,
                 since_open: np.ndarray, since_plugged: np.ndarray, plugged) -> tuple[Pose, bool]:
    """Update the board's pose from the dark discs the cameras see.

    ``holes`` holds, per camera, the (9, 2) hole positions as found (relative to
    the grid's middle) and ``discs`` the (n, 2) positions of hole-like discs seen
    now, in the same frame. ``since_open`` and ``since_plugged`` (9,) are how long
    ago each hole was last seen open, and last seen plugged (infinite if never).
    ``plugged(pose)`` returns, as (9,), which holes the cameras would see plugged
    with the board at ``pose``: holes in plain view that show no disc.

    The current pose is tried first, provided every disc lies close to a hole
    (FOLLOWED_WITHIN). Then come the poses that put the most holes on discs,
    nearest first (``poses_to_try``). The first pose is taken that needs no more
    than one hole to have changed since it was last seen (``holes_changed``),
    because only one peg can go in or come out between two readings of the
    board. A pattern of open holes that appears somewhere else is therefore
    followed there and matched to the holes that were open. If no pose passes,
    holes that were out of sight for longer than BLIND_GAP_S are exempted, since
    they may have changed unseen. If no pose passes then either, what is seen
    contradicts what is remembered, and the pose is left as it is, unconfirmed.

    A pose other than the old one is fitted to the discs that lie on its holes,
    and then once more to the discs that lie close to its holes after that fit
    (``settle``). A disc pulled aside by a peg tip at the mouth of its hole
    therefore counts toward choosing the pose but does not pull the board with it.

    Returns the pose and whether it was confirmed by what was seen. An
    unconfirmed pose is the old one.
    """
    if not any(len(seen) for seen in discs):
        return pose, False
    within = FOLLOWED_WITHIN * radius
    fits = all(_distances(seen, pose.apply(expected)).min(axis=1).max() <= within for expected, seen in zip(holes, discs) if len(seen))
    left_open = since_open < since_plugged  # open when last seen
    left_plugged = since_plugged < since_open

    def changed(trial: Pose, known: np.ndarray) -> int:
        on_disc = np.zeros(N_HOLES, dtype=bool)
        for expected, seen in zip(holes, discs):
            if len(seen):
                on_disc |= (_distances(seen, trial.apply(expected)) <= radius).any(axis=0)
        # A hole that one camera sees plugged and another sees open has not been seen to change.
        return holes_changed(on_disc, plugged(trial) & ~on_disc, left_open & known, left_plugged & known)

    trials = None
    for known in (np.ones(N_HOLES, dtype=bool), np.minimum(since_open, since_plugged) <= BLIND_GAP_S):
        if fits and changed(pose, known) <= 1:
            return pose, True
        if trials is None:
            trials = poses_to_try(pose, holes, left_open, since_open <= BLIND_GAP_S, discs, pitch, radius)
        for trial in trials:
            if changed(trial, known) <= 1:
                settled = settle(settle(trial, holes, discs, pitch, radius), holes, discs, pitch, within)
                return (settled, True) if settled is not None else (pose, False)
    return pose, False


def holes_changed(on_disc: np.ndarray, plugged: np.ndarray, was_open: np.ndarray, was_plugged: np.ndarray) -> int:
    """How many holes have changed since they were last seen.

    All arguments are (9,) bool: which holes show a disc now, which are seen
    plugged now, and which were open and which plugged when last seen. A hole
    that was open and is plugged has had a peg put in. A hole that was plugged
    and shows a disc has had its peg taken out. A hole that is out of sight now,
    or was not seen before, does not count as changed.
    """
    return int((was_open & plugged).sum() + (was_plugged & on_disc).sum())


def poses_to_try(pose: Pose, holes: list[np.ndarray], left_open: np.ndarray, fresh: np.ndarray, discs: list[np.ndarray],
                 pitch: float, radius: float) -> list[Pose]:
    """Turns and shifts of the board that put its holes on the discs, nearest first.

    The arguments are those of ``follow_board``. ``left_open`` (9,) says which
    holes were open when last seen, and ``fresh`` (9,) which were seen open
    within the last BLIND_GAP_S. Every disc is tried as the new position of
    every hole, at each of a fan of small turns of the board. A hole lies on a
    disc when the disc's center is within the hole's radius of the hole's
    center. That is as far from the center as the visible part of a
    half-covered hole can lie.

    A trial is admitted if it puts at least two of the holes left open on
    discs, because the board carries its pattern of open holes with it.
    Otherwise a trial is admitted only if it moves the hole it is built on by
    no more than a hole's radius. A single disc could be any hole, or no hole,
    so it may only nudge the board while it still overlaps the place where its
    hole was expected. A trial that turns the board must also put holes on
    discs that are spread widely enough to show a turn (TURN_SPREAD_PITCHES2).
    Of the admitted trials, those that put the most holes on discs are
    returned, ordered by how little they move the board. A pose that leaves
    more discs unexplained than another is not a candidate.

    Trials that leave the board about where it is (STAYS_WITHIN_PITCHES) are
    the only ones returned in two cases.

    First, when they put as many holes on discs as any other trial. Two columns
    of open holes fit the board where it is and one spacing over equally well.
    Only the remembered state of the holes could distinguish the two, and that
    memory is sometimes wrong (a hand passing over an open hole hides its disc
    for a moment). A board does not jump by a whole hole spacing between two
    readings.

    Second, when a hole seen open a moment ago still shows its disc where it
    was. The board is then where it was, and a disc that only a distant pose
    would put a hole on is not a hole. It is a dark fitting of the board, a
    shadow or a fold of a sleeve.

    If a board did jump by a whole spacing between two readings, so that an
    open hole landed where another was, it is read one hole off until what is
    seen contradicts that position. It is found again a second later.
    """
    within = FOLLOWED_WITHIN * radius
    # A trial is built on one disc and one hole of the camera that sees the disc.
    disc = np.concatenate([np.repeat(seen, N_HOLES, axis=0) for seen in discs])
    hole = np.concatenate([np.tile(expected, (len(seen), 1)) for expected, seen in zip(holes, discs)])
    carried = np.linalg.norm(disc - pose.apply(hole), axis=1)  # how far a trial moves the hole it is built on
    # Trial turns close enough together that the hole farthest from the one a
    # trial is built on (the opposite corner of the grid) moves by no more than
    # ``within`` from one trial to the next.
    step = within / (2.0 * np.sqrt(2.0) * pitch)
    count = int(np.ceil(MAX_FOLLOW_TURN_RAD / step))
    trials: dict[tuple, tuple] = {}
    held_in_place = False  # some trial that leaves the board about where it is puts a hole seen open a moment ago on a disc
    for n in range(-count, count + 1):
        turn = n * step
        rotation = _rotation(pose.angle + turn)
        shifts = disc - hole @ rotation.T
        on_disc = np.zeros((len(shifts), N_HOLES), dtype=bool)
        for expected, seen in zip(holes, discs):
            if len(seen):
                placed = ((expected @ rotation.T)[None] + shifts[:, None]).reshape(-1, 2)
                on_disc |= (_distances(placed, seen).min(axis=1) <= radius).reshape(-1, N_HOLES)
        moved = carried + abs(turn) * np.sqrt(2.0) * pitch
        admitted = ((on_disc & left_open).sum(axis=1) >= 2) | (carried <= radius)
        if n:
            admitted &= _spread(on_disc, holes[0]) > TURN_SPREAD_PITCHES2 * pitch**2
        held_in_place |= bool((admitted & (moved < STAYS_WITHIN_PITCHES * pitch) & (on_disc & fresh).any(axis=1)).any())
        for i in np.nonzero(admitted)[0]:
            # Trials built on different discs of the same placement of the board
            # differ by less than ``within``. One of them is enough.
            same = (n, int(round(shifts[i, 0] / within)), int(round(shifts[i, 1] / within)))
            rank = (-int(on_disc[i].sum()), float(moved[i]))
            if same not in trials or rank < trials[same][0]:
                trials[same] = (rank, Pose(pose.angle + turn, (float(shifts[i, 0]), float(shifts[i, 1]))))
    ranked = sorted(trials.values(), key=lambda entry: entry[0])
    staying = [entry for entry in ranked if entry[0][1] < STAYS_WITHIN_PITCHES * pitch]
    if staying and (held_in_place or staying[0][0][0] == ranked[0][0][0]):
        ranked = staying
    return [trial for (count, _), trial in ranked if count == ranked[0][0][0]]


def settle(pose: Pose | None, holes: list[np.ndarray], discs: list[np.ndarray], pitch: float, reach: float) -> Pose | None:
    """Fit a pose to the discs that lie within ``reach`` of where it puts a hole.

    The turn is taken from the fit only if those holes are spread widely enough
    to show one (TURN_SPREAD_PITCHES2); otherwise the pose keeps its turn and is
    only shifted. Returns None when no disc lies that close to a hole, or when
    there is no pose to start from.
    """
    if pose is None:
        return None
    source, target, which = [], [], []
    for expected, seen in zip(holes, discs):
        if len(seen):
            gap = _distances(seen, pose.apply(expected))
            on_hole = gap.min(axis=1) <= reach
            which.append(gap.argmin(axis=1)[on_hole])
            source.append(expected[which[-1]])
            target.append(seen[on_hole])
    if not sum(len(found) for found in which):
        return None
    source, target = np.concatenate(source), np.concatenate(target)
    seen_on = np.zeros((1, N_HOLES), dtype=bool)
    seen_on[0, np.concatenate(which)] = True
    if _spread(seen_on, holes[0])[0] > TURN_SPREAD_PITCHES2 * pitch**2:
        return fit_pose(source, target)
    shift = (target - source @ _rotation(pose.angle).T).mean(axis=0)
    return Pose(pose.angle, (float(shift[0]), float(shift[1])))


def _spread(chosen: np.ndarray, holes: np.ndarray) -> np.ndarray:
    """How widely the chosen holes are spread: the sum of their squared distances
    from their middle, for each row of ``chosen`` (n, 9) bool. Each hole counts
    once, however many cameras see it."""
    count = np.maximum(chosen.sum(axis=1), 1)
    middle = chosen @ holes / count[:, None]
    return chosen @ np.square(holes).sum(axis=1) - count * np.square(middle).sum(axis=1)


def _distances(points: np.ndarray, others: np.ndarray) -> np.ndarray:
    """Distance from each of (n, 2) points to each of (m, 2) others, as (n, m)."""
    step = points[:, None] - others[None]
    return np.hypot(step[..., 0], step[..., 1])


def relocate(holes: np.ndarray, discs: np.ndarray, pitch: float, previous: Pose) -> Pose | None:
    """Find the board again from scratch after it has moved out from under the holes.

    ``holes`` are the (9, 2) hole positions as found and ``discs`` the hole-like
    discs one camera sees now, both relative to the grid's middle as found. The
    discs must show a 3 x 3 lattice of the board's own spacing, with enough of its
    holes open to fix where the grid lies. A square grid looks the same after a
    quarter turn. Of the four ways to match the holes to it, the one that turns
    the board least from ``previous`` is taken.
    """
    fit = fit_grid(discs, (0.9 * pitch, 1.1 * pitch)) if len(discs) >= 4 else None
    if fit is None or not spans_grid(fit["seen"]):
        return None
    index = world_order(holes).reshape(3, 3)
    best, least = None, np.inf
    for quarter_turns in range(4):
        order = np.rot90(index, quarter_turns).reshape(-1)
        pose = fit_pose(holes[order][fit["seen"]], fit["grid"][fit["seen"]])
        turn = abs((pose.angle - previous.angle + np.pi) % (2.0 * np.pi) - np.pi)
        if turn < least:
            best, least = pose, turn
    return best


def behind_pegs(points: np.ndarray, holes: np.ndarray, camera_xy: np.ndarray, camera_height: float, peg_height: float,
                half_width: float) -> np.ndarray:
    """Which points of the board top a peg standing in each hole would hide from a camera.

    ``points`` (n, 2) and ``holes`` (m, 2) lie on the board top and
    ``camera_height`` is the camera's height above it. Seen from the camera, a peg
    covers the board from its own hole out to where the line of sight grazing its
    top comes down again. Returns (n, m) bool: [i, j] is True when point i lies
    within ``half_width`` of that stretch for a peg ``peg_height`` tall in hole j.
    A peg straight below the camera hides only its own hole.
    """
    away = holes - np.asarray(camera_xy, dtype=float)
    distance = np.linalg.norm(away, axis=1)
    away = away / np.maximum(distance, 1e-9)[:, None]
    cover = peg_height * distance / (camera_height - peg_height)
    offset = np.asarray(points, dtype=float)[:, None, :] - holes[None, :, :]
    along = np.clip(np.einsum("ijc,jc->ij", offset, away), 0.0, cover[None, :])
    return np.linalg.norm(offset - along[..., None] * away[None], axis=2) < half_width


@dataclass
class DepthView:
    """What one camera's depth sensor shows around the board at one instant.

    Positions are on the plane of the board top, relative to the middle of the
    hole grid as this camera sees it. Each reading is projected onto that plane
    along its own line of sight, the same way the camera's hole positions were, so
    that the sensor's range bias does not shift readings relative to the holes.
    """

    camera_xy: np.ndarray  # (2,) the point of the plane below the camera
    camera_height: float  # of the camera above the plane
    focal: float  # focal length of the depth image, in pixels
    shadow: np.ndarray  # (n, 2) where each reading's line of sight ends on the plane
    height: np.ndarray  # (n,) how far above the board top (as this camera reads it) the surface on that line is
    world: np.ndarray  # (n, 2) where that surface is on the table

    def readings_expected(self, places: np.ndarray, area: float | np.ndarray) -> np.ndarray:
        """How many depth pixels look at a patch of the plane of the given area at each place."""
        away = np.hypot(np.linalg.norm(places - self.camera_xy, axis=1), self.camera_height)
        return area * self.camera_height / away**3 * self.focal**2


def bare_board(view: DepthView, places: np.ndarray, radius: float, reach: float, own_peg: bool) -> np.ndarray:
    """Whether a camera's depth sensor shows bare board around each of some places.

    ``places`` (m, 2) are in the frame of ``view``, ``radius`` is that of a hole
    and "around" means within ``reach``. Returns (m,) int8:

    * 1: the sensor shows the board top there;
    * 0: something covers it (a hand, a sleeve, a peg standing in front), or the
      surface beside the hole lies below the board top, so the board is not there;
    * -1: too few readings to tell.

    With ``own_peg`` the places are holes, and what a peg standing in the hole
    itself would show is not counted as cover. That is a surface on the hole's
    vertical axis, within a peg's thickness of it, and no higher than a peg can
    stand.
    """
    # Most readings lie nowhere near the places asked about. Drop them first.
    near = ((view.shadow > places.min(axis=0) - reach) & (view.shadow < places.max(axis=0) + reach)).all(axis=1)
    shadow, height = view.shadow[near], view.height[near]
    distance = _distances(shadow, places)
    around = distance <= reach
    cover = (height > RAISED_M)[:, None] & around
    if own_peg:
        # The point of the axis at a reading's height appears, on the plane of
        # the board top, beyond the hole. The offset is how far its line of
        # sight still travels before it comes down to the plane, and the peg's
        # thickness is magnified by the same factor.
        further = (height / (view.camera_height - height))[:, None]
        seen_at = places[None] + (places - view.camera_xy)[None] * further[..., None]
        off_axis = np.linalg.norm(shadow[:, None] - seen_at, axis=2)
        cover &= ~((off_axis <= (radius + DEPTH_BLEED_M) * (1.0 + further)) & (height <= PEG_MAX_ABOVE_BOARD_M)[:, None])
    # A reading below the top is correct inside an open hole, but not beside it.
    cover |= (height < -RAISED_M)[:, None] & around & (distance > radius)
    readings = around.sum(axis=0)
    bare = np.where(cover.sum(axis=0) >= COVERED_SHARE * np.maximum(readings, 1), 0, 1).astype(np.int8)
    bare[readings < MIN_DEPTH_SHARE * view.readings_expected(places, np.pi * reach**2)] = -1
    return bare


def standing_pegs(view: DepthView, holes: np.ndarray, radius: float) -> np.ndarray:
    """Whether a camera's depth sensor shows a peg standing in each hole.

    Seen from the camera, a peg hides a stretch of the board top that runs from
    its hole straight away from the camera. The point of the hole's axis at
    height z appears z d / (H - z) beyond the hole, for a camera H above the top
    and d from the hole. The stretch examined lies between the points RAISED_M
    and PEG_MIN_ABOVE_BOARD_M up the axis, and is as wide as the hole. Lower
    down, a peg cannot be distinguished from the board. Higher up, a short peg
    has ended. A peg of any make must show there. A reading may lie higher than
    the point where its line of sight would meet the near side of a peg as thick
    as the hole. Such a reading is on something between the camera and the peg:
    a hand, or a tall peg in a hole nearer the camera.

    A peg is higher than the board on either side of it. Heights on the stretch
    are therefore measured from the board as it reads beside the stretch, at the
    same distance from the camera, where bare board shows there. One level for
    the whole top is not accurate enough. A depth sensor's error changes across
    its image, so bare board on the stretch can read above that level by more
    than the height a peg must reach to count (ABOVE_BOARD_M). The board beside
    the stretch is read with nearly the same error. Where too little bare board
    shows beside the stretch, the one level is used.

    ``holes`` (m, 2) are in the frame of ``view``. Returns (m,) int8:

    * 1: a peg is in the hole;
    * 0: the stretch shows the bare board, so no peg is;
    * -1: cannot tell, because there are too few readings, something is in the
      way, or the readings fit neither case.
    """
    away = holes - view.camera_xy
    distance = np.linalg.norm(away, axis=1)
    away = away / np.maximum(distance, 1e-9)[:, None]
    offset = view.shadow[:, None, :] - holes[None, :, :]
    along = np.einsum("ijc,jc->ij", offset, away)
    across = np.abs(offset[..., 1] * away[None, :, 0] - offset[..., 0] * away[None, :, 1])
    first = RAISED_M * distance / (view.camera_height - RAISED_M)
    last = PEG_MIN_ABOVE_BOARD_M * distance / (view.camera_height - PEG_MIN_ABOVE_BOARD_M)
    beyond = (along >= first[None]) & (along <= last[None])
    stretch = beyond & (across <= radius)
    # Each flank begins where the smeared edge of a peg on the stretch has ended,
    # and is as wide as its distance from the stretch's center line.
    clear_of_peg = radius + DEPTH_BLEED_M
    flank = beyond & (across > clear_of_peg) & (across <= 2.0 * clear_of_peg) & (np.abs(view.height) < RAISED_M)[:, None]
    enough = flank.sum(axis=0) >= MIN_DEPTH_SHARE * view.readings_expected(holes, 2.0 * clear_of_peg * (last - first))
    level = np.array([np.median(view.height[flank[:, j]]) if enough[j] else 0.0 for j in range(len(holes))])
    height = view.height[:, None] - level[None]
    near_side = (along + radius) * view.camera_height / (distance[None] + along)
    in_front = stretch & (height > near_side + ABOVE_BOARD_M)
    on_peg = stretch & (height > ABOVE_BOARD_M) & ~in_front
    readings = stretch.sum(axis=0)
    few = COVERED_SHARE * np.maximum(readings, 1)
    clear = (readings >= MIN_DEPTH_SHARE * view.readings_expected(holes, 2.0 * radius * (last - first))) & (in_front.sum(axis=0) < few)
    pegs = np.full(len(holes), -1, dtype=np.int8)
    pegs[clear & (on_peg.sum(axis=0) >= PEG_SHARE * readings)] = 1
    pegs[clear & (on_peg.sum(axis=0) < few)] = 0
    return pegs


# ---------------------------------------------------------------------------
# The board as found
# ---------------------------------------------------------------------------


@dataclass
class View:
    """What one camera knows about the board."""

    center: np.ndarray  # (2,) middle of the hole grid on the board-top plane, as this camera sees it
    holes: np.ndarray  # (9, 2) hole centers relative to ``center``
    contrast: np.ndarray  # (9,) disc response of each hole when it is empty
    level: float  # height of the board top as this camera's depth sensor reads it


@dataclass
class Board:
    """The board at the instant it was found, in world coordinates.

    Each camera has its own hole positions on the plane of the board top, and its
    own reading of how high that top is. They differ from camera to camera by a few
    millimeters (the residue of the camera calibration and of each depth sensor's
    bias), and reading each camera's images against its own numbers keeps that
    residue out of the reading.
    """

    top: float  # height of the top face above the table
    pitch: float  # hole spacing
    radius: float  # of a hole, as the cameras see it
    center: np.ndarray  # (2,) middle of the hole grid
    holes: np.ndarray  # (9, 2) hole centers relative to ``center``
    views: dict[str, View]
    found_at: float  # time at which all of this was measured

    @property
    def cell(self) -> float:
        """Cell size of the views in which holes are read."""
        return self.radius / CELLS_PER_RADIUS

    @classmethod
    def from_apparatus(cls, apparatus: dict) -> "Board":
        holes = np.array(apparatus["holes"], dtype=float)[:, :2]
        views = {}
        for serial, seen in apparatus["cameras"].items():
            position = np.array(seen["holes"], dtype=float)
            views[serial] = View(position.mean(axis=0), position - position.mean(axis=0),
                                 np.array(seen["contrast"], dtype=float), float(seen["top_by_depth_m"]))
        return cls(float(apparatus["board_top_m"]), float(apparatus["hole_pitch_m"]), float(apparatus["hole_radius_m"]),
                   holes.mean(axis=0), holes - holes.mean(axis=0), views, float(apparatus["found_at_s"]))


# ---------------------------------------------------------------------------
# Finding the board
# ---------------------------------------------------------------------------


def _time_span(scene: TableScene) -> tuple[float, float]:
    """Stretch of the common timeline on which every camera in use has frames."""
    offsets = scene.rig.time_offset_s
    starts = [scene.cameras[s].color_time[0] + offsets.get(s, 0.0) for s in scene.serials]
    ends = [scene.cameras[s].color_time[-1] + offsets.get(s, 0.0) for s in scene.serials]
    return float(max(starts)), float(min(ends))


def flat_tops(heights: np.ndarray, cell_m: float) -> list[tuple[float, np.ndarray]]:
    """Flat raised patches of a height map, as (height, mask), largest first.

    Raised cells are grouped by height. The most common heights are taken in turn,
    and the connected cells within PLATEAU_BAND_M of each form a candidate top.
    """
    raised = np.isfinite(heights) & (heights > BOARD_HEIGHT_RANGE_M[0]) & (heights < BOARD_HEIGHT_RANGE_M[1])
    if not raised.any():
        return []
    width = PLATEAU_BAND_M / 2.0
    edges = np.arange(BOARD_HEIGHT_RANGE_M[0], BOARD_HEIGHT_RANGE_M[1] + width, width)
    counts, _ = np.histogram(heights[raised], bins=edges)
    known = np.nan_to_num(heights, nan=-1.0)
    tops, taken = [], np.zeros(len(counts), dtype=bool)
    for b in np.argsort(counts)[::-1]:
        if counts[b] * cell_m * cell_m < BOARD_MIN_AREA_M2 / 4.0:
            break  # too few cells at this height to be most of a board
        if taken[max(0, b - 2):b + 3].any():
            continue  # this height already belongs to a top taken before
        taken[b] = True
        level = edges[b] + width / 2.0
        n, labels, stats, _ = cv2.connectedComponentsWithStats((np.abs(known - level) < PLATEAU_BAND_M).astype(np.uint8),
                                                               connectivity=8)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] * cell_m * cell_m >= BOARD_MIN_AREA_M2:
                tops.append((float(np.median(heights[labels == i])), labels == i))
    return sorted(tops, key=lambda top: -int(top[1].sum()))


def footprint(mask: np.ndarray) -> np.ndarray:
    """Outline of a flat top as a convex polygon, (n, 2) in cells (column, row).

    Pegs standing in the board, and the arm that reaches over it for much of a
    recording, leave dents and gaps in the top as the height map shows it. The
    convex outline closes them. A board that is itself not convex (two panels set
    at a step) gets its corners bridged.
    """
    cells = cv2.findNonZero(mask.astype(np.uint8))
    hull = cv2.convexHull(cells)
    # Corners closer together than a cell and a half are noise in the height map.
    return cv2.approxPolyDP(hull, 1.5, True).reshape(-1, 2).astype(float)


def dark_spots(gray: np.ndarray, cell_m: float) -> np.ndarray:
    """Round dark spots of hole size in a flattened gray view.

    Returns (n, 3): x and y in meters from the view's corner, and diameter.
    """
    gray = cv2.GaussianBlur(gray, (0, 0), SEARCH_SMOOTHING_M / cell_m)
    # Closing with a disc wider than any hole paints the holes over with the board
    # around them. Where the closed image is brighter than the original, the
    # original has something dark and small.
    size = int(round(1.25 * HOLE_DIAMETER_RANGE_M[1] / cell_m)) | 1
    board = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    darker = cv2.subtract(board, gray)
    # The threshold is a quarter of the strongest darkening in the view, and never
    # less than ten gray levels, which is above the grain of wood and laminate.
    level = max(10.0, 0.25 * float(np.percentile(darker, 99.5)))
    n, labels, stats, centers = cv2.connectedComponentsWithStats((darker > level).astype(np.uint8), connectivity=8)
    # A spot's width is measured where it is half as dark as at its darkest
    # point. Unlike the width at the threshold above, that width does not grow
    # with the blur of the picture.
    darkest = np.zeros(n)
    np.maximum.at(darkest, labels, darker)
    half_dark = np.bincount(labels[darker >= 0.5 * darkest[labels]], minlength=n)
    spots = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA] * cell_m * cell_m
        width, height = stats[i, cv2.CC_STAT_WIDTH] * cell_m, stats[i, cv2.CC_STAT_HEIGHT] * cell_m
        diameter = 2.0 * np.sqrt(half_dark[i] * cell_m * cell_m / np.pi)
        # A round spot fills most of its bounding box (a disc fills 0.79 of it)
        # and is not much longer than it is wide. Hinges, slots and engraved
        # lines fail this.
        if (HOLE_DIAMETER_RANGE_M[0] <= diameter <= HOLE_DIAMETER_RANGE_M[1]
                and area >= 0.6 * width * height and 0.6 <= width / height <= 1.0 / 0.6):
            spots.append(((centers[i][0] + 0.5) * cell_m, (centers[i][1] + 0.5) * cell_m, diameter))
    return np.array(spots, dtype=float).reshape(-1, 3)


def _grid_in_view(scene: TableScene, serial: str, t: float, patch: Region, height: float) -> dict | None:
    """The hole grid as one camera sees it at one instant, or None (also when its picture cannot be decoded)."""
    picture = scene.color(serial, t)
    if picture is None:
        return None
    gray = cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)
    spots = dark_spots(scene.flatten(serial, gray, patch, height, SEARCH_CELL_M), SEARCH_CELL_M)
    if len(spots) < MIN_HOLES_SEEN:
        return None
    fit = fit_grid(spots[:, :2])
    if fit is None or fit["seen"].sum() < MIN_HOLES_SEEN or not spans_grid(fit["seen"]):
        return None
    to_node = np.linalg.norm(spots[:, None, :2] - fit["grid"][None], axis=2).min(axis=1)
    fit["diameter"] = float(np.median(spots[to_node < LATTICE_TOLERANCE * fit["pitch"], 2]))
    fit["grid"] = fit["grid"] + np.array([patch.x0, patch.y0])
    return fit


def _triangulated(scene: TableScene, on_plane: dict[str, np.ndarray], level: float) -> tuple[np.ndarray, float]:
    """Where the cameras' lines of sight to each hole meet: (9, 3) points and how
    far the lines miss each other (median over the holes)."""
    cameras = [scene.camera_position(serial) for serial in on_plane]
    rays = [np.column_stack([on_plane[serial], np.full(N_HOLES, level)]) - camera for serial, camera in zip(on_plane, cameras)]
    meet, miss = closest_point_to_rays(np.stack([np.broadcast_to(camera, (N_HOLES, 3)) for camera in cameras]), np.stack(rays))
    return meet, float(np.median(2.0 * miss))


def _candidate(scene: TableScene, t: float, grids: dict[str, dict], level: float, outline: np.ndarray, region: Region) -> dict | None:
    """Check one sighting of a hole grid, at time ``t``, against the top it was seen on.

    Returns None when the dark spots are not holes in this top: they lie outside
    it, a depth sensor finds something in front of them, or two cameras' lines of
    sight to them meet above or below it. Otherwise returns the hole positions per
    camera in one common order, the holes in the world, the height of the top, and
    whether a second camera confirmed them.
    """
    first = scene.rig.reference if scene.rig.reference in grids else next(iter(grids))
    # All cameras use one hole order. It is fixed in the world for the first
    # camera. The other cameras' grids differ from the first by only millimeters,
    # so their holes are matched to it by position within the grid.
    order = world_order(grids[first]["grid"])
    layout = grids[first]["grid"][order] - grids[first]["grid"].mean(axis=0)
    on_plane, seen = {}, {}
    for serial, grid in grids.items():
        own = grid["grid"] - grid["grid"].mean(axis=0)
        match = np.linalg.norm(own[None] - layout[:, None], axis=2).argmin(axis=1)
        if len(set(match.tolist())) == N_HOLES:
            on_plane[serial], seen[serial] = grid["grid"][match], grid["seen"][match]
    cells = region.cell_of(on_plane[first], MAP_CELL_M).astype(np.float32)
    polygon = outline.reshape(-1, 1, 2).astype(np.float32)
    if any(cv2.pointPolygonTest(polygon, (float(c), float(r)), False) < 0 for c, r in cells[seen[first]]):
        return None
    for serial in on_plane:
        # A hole lies in the surface, so the depth sensor must not find anything
        # in front of it. The dark top of a peg standing on a block fails this.
        spots = np.column_stack([on_plane[serial][seen[serial]], np.full(int(seen[serial].sum()), level)])
        if (scene.clear_view(serial, scene.depth(serial, t), spots) == 0).any():
            return None

    top, holes, confirmed = level, on_plane[first], False
    if len(on_plane) >= 2:
        # The hole is where the cameras' lines of sight to it meet. The hand's
        # joints are placed the same way.
        meet, miss = _triangulated(scene, on_plane, level)
        if not np.isfinite(meet).all() or abs(float(np.median(meet[:, 2])) - level) > SAME_SURFACE_M or miss > SAME_SURFACE_M:
            return None
        top, holes, confirmed = float(np.median(meet[:, 2])), meet[:, :2], True
        for serial in on_plane:
            camera = scene.camera_position(serial)
            ray = np.column_stack([on_plane[serial], np.full(N_HOLES, level)]) - camera
            on_plane[serial] = (camera + ray * ((top - camera[2]) / ray[:, 2])[:, None])[:, :2]
    return {"on_plane": on_plane, "seen": seen, "holes": holes, "top": top, "confirmed": confirmed,
            "diameter": float(np.median([grids[serial]["diameter"] for serial in on_plane])),
            "extra": max(grids[serial]["extra"] for serial in on_plane)}


def locate(scene: TableScene, skeleton: Skeleton3D) -> dict | None:
    """Find a nine-hole board on the table.

    Returns None when no flat raised surface shows at least six round dark spots
    on a 3 x 3 square lattice that lie in that surface. The score is the share of
    the nine holes seen at once by the camera that saw the most (at most 0.9 from
    one camera), plus 0.1 when a second camera's lines of sight to the same holes
    meet the first's in the board's top. It is halved when three or more further
    nodes of the lattice, outside the 3 x 3 window, have a dark spot on them.
    """
    palms = [hand.xyz[:, list(PALM), :2].reshape(-1, 2) for hand in skeleton.hands]
    region = scene.working_region(np.concatenate(palms) if palms else None)
    start, end = _time_span(scene)
    instants = np.linspace(min(start + CAMERA_SETTLING_S, end), end, SEARCH_INSTANTS)
    with missing_is_fine():
        per_camera = {serial: np.nanmedian(np.stack([scene.height_map(float(t), region, MAP_CELL_M, serials=[serial])
                                                     for t in instants]), axis=0) for serial in scene.serials}
        heights = np.fmax.reduce(list(per_camera.values()))

    best, best_key = None, (0, 0.0)
    for level, mask in flat_tops(heights, MAP_CELL_M):
        outline = footprint(mask)
        rim = 3  # cells: the height map's edge of a slab is ragged by a cell or two
        corners = region.point_of(np.array([outline.min(axis=0) - rim, outline.max(axis=0) + rim]), MAP_CELL_M)
        patch = Region(*corners[0], *corners[1])
        for t in instants:
            grids = {serial: _grid_in_view(scene, serial, float(t), patch, level) for serial in scene.serials}
            grids = {serial: grid for serial, grid in grids.items() if grid is not None}
            if not grids:
                continue
            key = (sum(int(g["seen"].sum()) for g in grids.values()), -sum(g["rms"] for g in grids.values()))
            if key <= best_key:
                continue
            found = _candidate(scene, float(t), grids, level, outline, region)
            if found is not None:
                best_key, best = key, (found, mask, outline, float(t))
    if best is None:
        return None
    found, mask, outline, t = best
    top, holes, on_plane, seen = found["top"], found["holes"], found["on_plane"], found["seen"]
    rows = holes.reshape(3, 3, 2)
    pitch = float(np.mean([np.linalg.norm(np.diff(rows, axis=0), axis=2).mean(),
                           np.linalg.norm(np.diff(rows, axis=1), axis=2).mean()]))
    radius = found["diameter"] / 2.0

    board = Board(top, pitch, radius, holes.mean(axis=0), holes - holes.mean(axis=0), {}, t)
    cameras = {}
    for serial, position in on_plane.items():
        # Each of these cameras showed the grid in its picture at this instant, so
        # the picture can be decoded.
        gray = cv2.cvtColor(scene.color(serial, t), cv2.COLOR_BGR2GRAY)
        zone, response = _response_around(scene, serial, board, gray, position, 0.0)
        value = _response_at(response, zone, board.cell, position)
        # A hole that was filled or hidden when the board was found is given the
        # typical contrast of the holes this camera did see.
        contrast = np.where(seen[serial], value, np.median(value[seen[serial]]))
        with missing_is_fine():
            own_level = float(np.nanmedian(per_camera[serial][mask]))
        cameras[serial] = {"holes": [[round(float(x), 4), round(float(y), 4)] for x, y in position],
                           "contrast": [round(float(c), 3) for c in contrast],
                           "top_by_depth_m": round(own_level if np.isfinite(own_level) else top, 4)}

    most = max(int(s.sum()) for s in seen.values())
    score = min(1.0, 0.9 * most / N_HOLES + (0.1 if found["confirmed"] else 0.0))
    if found["extra"] >= 3:
        score *= 0.5
    sites = [[round(float(x), 4), round(float(y), 4), round(top, 4)] for x, y in holes]
    closed = np.vstack([outline, outline[:1]])
    return {
        "score": round(score, 2),
        "board_top_m": round(top, 4),
        "hole_pitch_m": round(pitch, 4),
        "hole_radius_m": round(radius, 4),
        "holes": sites,
        "found_at_s": round(t, 3),
        "cameras": cameras,
        "display": {"sites": sites,
                    "outline": [[round(float(x), 4), round(float(y), 4), round(top, 4)] for x, y in region.point_of(closed, MAP_CELL_M)]},
    }


# ---------------------------------------------------------------------------
# Looking at the board at one instant
# ---------------------------------------------------------------------------


@dataclass
class Observation:
    """What the cameras showed of the board at one instant, before any judgment.

    A camera without a frame near the instant is missing from the dicts.
    """

    time: float
    pose: Pose
    followed: bool  # an open hole was seen where the pose puts one
    # Per camera, (9,): strength of the round dark disc at each hole, as a fraction
    # of that hole's contrast when empty. 0 = no disc, NaN = a disc that is not in
    # the board.
    disc: dict[str, np.ndarray]
    # Per camera, (9,): 1 = the depth sensor shows bare board (or the hole's own
    # peg) around the hole, 0 = something covers it, -1 = no depth reading.
    sight: dict[str, np.ndarray]
    # Per camera, (9,): 1 = the depth sensor shows a peg standing in the hole,
    # 0 = it shows bare board where a peg would stand, -1 = cannot tell.
    peg: dict[str, np.ndarray]
    stray: dict[str, np.ndarray]  # per camera (9,): a hole-like disc lies near this hole but on no hole
    held: np.ndarray  # (9,) something that could be holding a peg is within reach of the hole
    # (9,) when each hole was last seen open and when it was last seen plugged,
    # this instant included; NaN if never.
    open_at: np.ndarray
    plugged_at: np.ndarray

    @property
    def lost(self) -> bool:
        """The board is not where the pose puts it: hole-like discs are seen off
        the holes and none on them."""
        return not self.followed and any(s.any() for s in self.stray.values())


def _response_around(scene: TableScene, serial: str, board: Board, gray: np.ndarray, holes: np.ndarray,
                     reach_pitches: float) -> tuple[Region, np.ndarray]:
    """Disc response of one camera's flattened view around the hole grid, out to
    ``reach_pitches`` hole spacings beyond the outermost holes."""
    # The margin beyond the reach leaves room to judge the shape of a peak at its edge.
    margin = reach_pitches * board.pitch + (RING_OUTER + 1.5) * board.radius + board.cell
    low, high = holes.min(axis=0) - margin, holes.max(axis=0) + margin
    zone = Region(float(low[0]), float(low[1]), float(high[0]), float(high[1]))
    return zone, disc_response(scene.flatten(serial, gray, zone, board.top, board.cell))


def _response_at(response: np.ndarray, zone: Region, cell: float, points: np.ndarray) -> np.ndarray:
    """Response at each point, taking the larger of the cells it lies between."""
    widened = cv2.dilate(response, np.ones((3, 3), np.uint8))
    at = np.round(zone.cell_of(points, cell)).astype(int)
    inside = (at[:, 0] >= 0) & (at[:, 0] < response.shape[1]) & (at[:, 1] >= 0) & (at[:, 1] < response.shape[0])
    value = np.zeros(len(points))
    value[inside] = widened[at[inside, 1], at[inside, 0]]
    return value


def _gray_frame(scene: TableScene, serial: str, t: float) -> np.ndarray | None:
    """One camera's picture at time ``t`` in gray. None if it has no frame near ``t``, or its file cannot be decoded."""
    camera = scene.cameras[serial]
    i = scene.color_index(serial, t)
    if abs(camera.color_time[i] + scene.rig.time_offset_s.get(serial, 0.0) - t) > MAX_FRAME_GAP_S:
        return None
    picture = scene.color_frame(serial, i)
    return None if picture is None else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)


def _depth_view(scene: TableScene, board: Board, serial: str, t: float, center: np.ndarray) -> DepthView | None:
    """One camera's depth readings around ``center`` (the middle of the hole grid
    in the world) at time ``t``, or None if it has no depth frame near that time."""
    j = scene.depth_index_near(serial, t, MAX_FRAME_GAP_S)
    if j is None:
        return None
    depth = scene.depth_frame(serial, j)
    calibration = scene.cameras[serial].calibration
    world_from_camera = scene.rig.world_from_camera[serial]
    # Only the part of the depth image that can show the board's surroundings is
    # turned into points: a box around the board, 0.3 m high (a forearm's height).
    reach = 1.5 * board.pitch + HELD_PEG_REACH_M
    box = np.array([[center[0] + dx * reach, center[1] + dy * reach, z]
                    for dx in (-1.0, 1.0) for dy in (-1.0, 1.0) for z in (0.0, 0.3)])
    pixels = calibration.depth.project(calibration.color_from_depth.inverse().apply(world_from_camera.inverse().apply(box)))
    points = np.zeros((0, 3))
    if np.isfinite(pixels).all():
        u0, v0 = np.floor(pixels.min(axis=0)).astype(int).clip(0)
        u1, v1 = np.ceil(pixels.max(axis=0)).astype(int) + 1
        window = np.zeros_like(depth)
        window[v0:v1, u0:u1] = depth[v0:v1, u0:u1]
        points = world_from_camera.apply(calibration.depth_points(window, max_range_m=1.8)[0])
    eye = scene.camera_position(serial)
    points = points[(np.abs(points[:, :2] - center) < reach).all(axis=1) & (points[:, 2] < eye[2] - PEG_MAX_ABOVE_BOARD_M)]
    view = board.views[serial]
    to_top = (eye[2] - board.top) / (eye[2] - points[:, 2])
    shadow = eye[:2] + (points[:, :2] - eye[:2]) * to_top[:, None]
    return DepthView(eye[:2] - view.center, float(eye[2] - board.top), calibration.depth.fx, shadow - view.center,
                     points[:, 2] - view.level, points[:, :2])


def _hole_discs(scene: TableScene, board: Board, serial: str, gray: np.ndarray, pose: Pose,
                reach_pitches: float) -> tuple[np.ndarray, np.ndarray]:
    """Round dark discs one camera sees around the holes: positions (n, 2)
    relative to the grid's middle as found, and strengths (n,)."""
    view = board.views[serial]
    zone, response = _response_around(scene, serial, board, gray, view.center + pose.apply(view.holes), reach_pitches)
    found = round_peaks(response, SEEN_FILLED * float(np.median(view.contrast)))
    return zone.point_of(found[:, :2], board.cell) - view.center, found[:, 2]


def observe(scene: TableScene, board: Board, t: float, last: Observation | None, joints: np.ndarray) -> Observation:
    """Look at the board at time ``t``.

    ``last`` is the observation nearest in time among those already made. It is
    None for the first observation, which is made at the instant the board was
    found. The search for the board starts from the pose in ``last`` and uses
    the hole states remembered there. ``joints`` are the (n, 3) world positions
    of every tracked hand joint at ``t``.
    """
    start = last.pose if last is not None else Pose()
    # How long ago each hole was last seen open, and last seen plugged.
    since_open = np.full(N_HOLES, np.inf) if last is None else np.nan_to_num(np.abs(t - last.open_at), nan=np.inf)
    since_plugged = np.full(N_HOLES, np.inf) if last is None else np.nan_to_num(np.abs(t - last.plugged_at), nan=np.inf)
    was_open = (since_open < since_plugged) & (since_open <= BLIND_GAP_S)
    grays = {serial: _gray_frame(scene, serial, t) for serial in board.views}
    serials = [serial for serial in board.views if grays[serial] is not None]
    as_hole = {serial: SEEN_EMPTY * float(np.median(board.views[serial].contrast)) for serial in serials}
    holes = [board.views[serial].holes for serial in serials]

    def depth_views(pose: Pose) -> dict:
        center = board.center + pose.apply(board.holes).mean(axis=0)
        return {serial: _depth_view(scene, board, serial, t, center) for serial in serials}

    depths = depth_views(start)

    def look(pose: Pose, reach_pitches: float) -> tuple[Pose, bool, dict, dict, bool]:
        """Follow the board from ``pose``, using the discs as dark as an open
        hole within ``reach_pitches`` of the holes.

        Returns the pose, whether it was confirmed, all discs seen, per camera
        and hole whether a hole-like disc lies near the hole but on no hole, and
        whether any hole-like disc in the board lies on no hole."""
        peaks = {serial: _hole_discs(scene, board, serial, grays[serial], pose, reach_pitches) for serial in serials}
        hole_like, in_board = [], []
        for serial in serials:
            position, strength = peaks[serial]
            dark = strength >= as_hole[serial]
            # A hole has bare board all around it. A dark round patch on a
            # fingernail or a fold of a sleeve does not, so it is not a hole.
            # Discs lying where holes were open a moment ago skip this check.
            known = _distances(position, pose.apply(board.views[serial].holes)[was_open]).min(axis=1, initial=np.inf) <= board.radius
            around = np.ones(len(position), dtype=np.int8)
            doubtful = dark & ~known
            if doubtful.any() and depths[serial] is not None:
                around[doubtful] = bare_board(depths[serial], position[doubtful], board.radius, RING_OUTER * board.radius, own_peg=False)
            hole_like.append(position[dark & (around != 0)])
            in_board.append(around[dark & (around != 0)] == 1)

        def plugged(trial: Pose) -> np.ndarray:
            """Which holes some camera would see plugged with the board at ``trial``."""
            none = np.zeros(N_HOLES, dtype=bool)
            for serial in serials:
                if depths[serial] is not None:
                    expected = trial.apply(board.views[serial].holes)
                    no_disc = _distances(peaks[serial][0], expected).min(axis=0, initial=np.inf) > board.radius
                    none |= no_disc & (bare_board(depths[serial], expected, board.radius, RING_OUTER * board.radius, own_peg=True) == 1)
            return none

        pose, followed = follow_board(pose, holes, hole_like, board.pitch, board.radius, since_open, since_plugged, plugged)
        stray, unexplained = {}, False
        for serial, discs, bare in zip(serials, hole_like, in_board):
            stray[serial], off_holes = discs_off_holes(discs[bare], pose.apply(board.views[serial].holes), board.radius, board.pitch)
            unexplained |= off_holes
        return pose, followed, peaks, stray, unexplained

    pose, followed, peaks, stray, unexplained = look(start, FOLLOW_PITCHES)
    if not followed and any(s.any() for s in stray.values()):
        # There are discs where no hole is expected, and none that can be
        # followed, so the board has moved farther. Look for its open holes over
        # a wider area. If that fails, search for the grid from scratch.
        pose, followed, peaks, stray, unexplained = look(start, RELOCATE_PITCHES)
        grids = [] if followed else [relocate(board.views[serial].holes, peaks[serial][0][peaks[serial][1] >= as_hole[serial]],
                                              board.pitch, start) for serial in serials]
        for moved in grids:
            if moved is not None:
                pose, followed, peaks, stray, unexplained = look(moved, FOLLOW_PITCHES)
                break
    if np.linalg.norm(np.subtract(pose.shift, start.shift)) > 0.5 * board.pitch:
        # The depth readings were gathered around where the board was. They
        # reach only half a spacing farther than needed, so gather them again.
        depths = depth_views(pose)

    disc, sight, peg = {}, {}, {}
    world = board.center + pose.apply(board.holes)
    held = np.zeros(N_HOLES, dtype=bool)
    if len(joints):
        tops = np.column_stack([world, np.full(N_HOLES, board.top)])
        held |= np.linalg.norm(joints[None] - tops[:, None], axis=2).min(axis=1) < HELD_PEG_REACH_M
    for serial in serials:
        view = board.views[serial]
        expected = pose.apply(view.holes)
        position, strength = peaks[serial]
        disc[serial] = np.zeros(N_HOLES)
        if len(position):
            # A hole's disc is the strongest round disc lying on it.
            disc[serial] = np.where(_distances(position, expected) <= board.radius, strength[:, None], 0.0).max(axis=0) / view.contrast
        if depths[serial] is None:
            sight[serial] = peg[serial] = np.full(N_HOLES, -1, dtype=np.int8)
            continue
        sight[serial] = bare_board(depths[serial], expected, board.radius, RING_OUTER * board.radius, own_peg=True)
        peg[serial] = standing_pegs(depths[serial], expected, board.radius)
        # A disc on something raised over the hole is not evidence about the hole.
        covered = bare_board(depths[serial], expected, board.radius, board.radius, own_peg=False) == 0
        disc[serial][covered & (disc[serial] >= SEEN_FILLED)] = np.nan
        # Anything within reach of a hole that is taller than a standing peg can
        # be may be a hand holding a peg there, whether or not the hand was tracked.
        tall = depths[serial].world[depths[serial].height > PEG_MAX_ABOVE_BOARD_M + RAISED_M]
        if len(tall):
            held |= np.linalg.norm(tall[None] - world[:, None], axis=2).min(axis=1) < HELD_PEG_REACH_M

    open_at = last.open_at.copy() if last is not None else np.full(N_HOLES, np.nan)
    plugged_at = last.plugged_at.copy() if last is not None else np.full(N_HOLES, np.nan)
    # The hole states seen now are remembered if a disc confirmed where the board
    # is, or if nothing contradicts the pose. A hole-like disc in the board that
    # lies on no hole contradicts it. Remembering the places read at this pose
    # as holes would then hold the board to a pose the discs do not support.
    if serials and (followed or not unexplained):
        eyes = {serial: (depths[serial].camera_xy, depths[serial].camera_height) for serial in serials if depths[serial] is not None}
        seen_open, seen_plugged = holes_as_seen(disc, sight, peg, held, {serial: pose.apply(board.views[serial].holes) for serial in serials},
                                                eyes, board.radius)
        open_at[seen_open] = t
        plugged_at[seen_plugged] = t
    return Observation(t, pose, bool(followed), disc, sight, peg, stray, held, open_at, plugged_at)


def discs_off_holes(discs: np.ndarray, holes: np.ndarray, radius: float, pitch: float) -> tuple[np.ndarray, bool]:
    """Find hole-like discs in the board that lie on no hole.

    ``discs`` (n, 2) are the discs as one camera sees them, and ``holes`` (9, 2)
    are the assumed hole positions. Returns two things. First, (9,) bool: the
    holes that have a disc near them (within STRAY_PITCHES) that is on no hole,
    which means the board has moved away from them. Second, whether any disc
    lies on no hole at all, however far from the holes, which means the board may
    not be where it is assumed to be.
    """
    to_hole = _distances(discs, holes)
    off_holes = to_hole.min(axis=1, initial=np.inf) > radius
    return (to_hole[off_holes] < STRAY_PITCHES * pitch).any(axis=0), bool(off_holes.any())


def holes_as_seen(disc: dict[str, np.ndarray], sight: dict[str, np.ndarray], peg: dict[str, np.ndarray], held: np.ndarray,
                  holes: dict[str, np.ndarray], eyes: dict[str, tuple[np.ndarray, float]], radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Which holes the cameras show open, and which plugged, at one instant: two
    (9,) bool. This is the state of the board that is carried from one reading
    to the next.

    ``disc``, ``sight`` and ``peg`` come from one reading, per camera, and
    ``held`` marks the holes with a hand within reach. ``holes`` holds each
    camera's (9, 2) hole positions. ``eyes`` holds, per camera, the point of the
    board top below the camera, in the same frame, with the camera's height above
    the board (cameras without depth readings are missing).

    A hole is open when some camera sees its dark disc. It is plugged when none
    does and some camera either finds the disc gone with bare board all around,
    or sees a peg standing in it with no hand within reach. The second sign is
    the only one available for a hole behind standing pegs, because a low camera
    cannot see its mouth. Without it such a hole would be remembered as open for
    as long as its peg stays in.
    """
    with np.errstate(invalid="ignore"):  # a covered hole has no disc strength
        seen_open = np.any([disc[serial] >= SEEN_EMPTY for serial in disc], axis=0)
        seen_plugged = np.any([(disc[serial] < SEEN_FILLED) & (sight[serial] == 1) for serial in disc], axis=0)
    for serial, (eye, height) in eyes.items():
        seen_plugged |= _own_peg_stands(peg[serial], holes[serial], eye, height, radius, seen_open) & ~held
    return seen_open, seen_plugged & ~seen_open


def interpret(board: Board, cameras: dict[str, np.ndarray], observations: list[Observation]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Judge every hole at every instant: empty, filled, or cannot tell.

    ``cameras`` maps each camera to its position in the world, and ``observations``
    are in time order. Returns the cameras combined, (T, 9), and each camera on its
    own, both as codes.

    One camera reads a hole as empty when it sees the hole's dark disc. It reads
    it as filled when its depth sensor shows a peg in it, or when the disc is gone
    although the depth sensor shows bare board around the hole. In both cases a
    peg in another hole must not be able to mislead. A hole nearer the camera that
    is not itself seen open at that instant may hold a peg. That peg hides the
    mouth of a hole behind it and, if it is tall, shows up where that hole's own
    peg would. How far a peg reaches is taken from the tallest peg of any make. A
    disc and a peg seen at one hole contradict each other, and the camera cannot
    tell. While the board is not where it was expected, no hole is read at all.

    If a camera's depth sensor is found to show this recording's pegs
    (``_shows_pegs``), its "no peg" readings are also used:

    * A disc that is gone with bare board all around is not read as a peg if the
      sensor shows no peg there (the color and depth pictures do not show a moving
      hand at the same instant).
    * While a hand is within reach of the hole, a missing disc is read as a peg
      only if the sensor shows the peg. A fingertip resting on a hole hides it as
      a peg does.
    * Where the mouth of a hole cannot be read (behind an upright peg, under a
      hand), bare board where its peg would be shows that the hole is empty,
      whether or not a hand is near. This requires the board to be where it is
      assumed to be at that instant: an open hole seen in its place, or a peg
      seen standing free where one is expected. Otherwise a board pushed away
      from its expected holes with all pegs in would show bare board at every
      peg position, although no peg has gone.

    The cameras are combined by using each one where the other cannot tell.
    Where one sees the hole open and the other reads it as filled, one of them is
    wrong and the hole is "cannot tell".
    """
    seen_open, plugged, stands, no_peg = ({s: np.zeros((len(observations), N_HOLES), dtype=bool) for s in board.views} for _ in range(4))
    in_place = {s: np.zeros((len(observations), 1), dtype=bool) for s in board.views}
    for i, seen in enumerate(observations):
        if seen.lost:
            continue  # holes at unknown places cannot be read
        with np.errstate(invalid="ignore"):  # a covered hole has no disc strength
            disc = {s: seen.disc[s] >= SEEN_EMPTY for s in seen.disc}
            gone = {s: seen.disc[s] < SEEN_FILLED for s in seen.disc}
        # A hole seen open at this instant holds no peg that could mislead the reading of another hole.
        any_open = np.any(list(disc.values()), axis=0) if disc else np.zeros(N_HOLES, dtype=bool)
        for s in seen.disc:
            view = board.views[s]
            holes = view.center + seen.pose.apply(view.holes)
            eye, height = cameras[s][:2], cameras[s][2] - board.top
            behind = behind_pegs(holes, holes, eye, height, PEG_MAX_ABOVE_BOARD_M, HIDDEN_WITHIN_RADII * board.radius)
            np.fill_diagonal(behind, False)
            hidden = (behind & ~any_open[None, :]).any(axis=1)
            seen_open[s][i] = disc[s]
            plugged[s][i] = gone[s] & (seen.sight[s] == 1) & ~hidden & ~seen.stray[s]
            stands[s][i] = _own_peg_stands(seen.peg[s], holes, eye, height, board.radius, any_open) & ~seen.stray[s]
            no_peg[s][i] = (seen.peg[s] == 0) & ~seen.stray[s]
            in_place[s][i] = seen.followed or (stands[s][i] & ~seen.held).any()

    held = np.array([seen.held for seen in observations]).reshape(-1, N_HOLES)
    views = {}
    for s in board.views:
        empty = seen_open[s]
        if _shows_pegs(plugged[s] & ~held, stands[s], no_peg[s]):
            empty = empty | (no_peg[s] & in_place[s] & ~plugged[s])
            plugged[s] &= ~no_peg[s] & (stands[s] | ~held)
        empty, filled = empty & ~stands[s], (plugged[s] | stands[s]) & ~seen_open[s]
        views[s] = np.where(empty, _EMPTY, np.where(filled, _FILLED, _UNKNOWN)).astype(np.int8)
    any_empty = np.any([view == _EMPTY for view in views.values()], axis=0)
    any_filled = np.any([view == _FILLED for view in views.values()], axis=0)
    states = np.where(any_empty & ~any_filled, _EMPTY, np.where(any_filled & ~any_empty, np.where(held, _HELD, _FILLED), _UNKNOWN))
    return states.astype(np.int8), views


def _shows_pegs(plugged: np.ndarray, stands: np.ndarray, no_peg: np.ndarray) -> bool:
    """Whether a camera's depth sensor shows the pegs of this recording.

    All arguments are (T, 9) bool: where the camera saw a hole plugged with no
    hand near, where its depth sensor showed a peg, and where it showed that there
    was none. The nine pegs of a test are alike. If, in the readings taken while
    a hole was seen plugged, the sensor showed the peg more often than it showed
    none, it shows these pegs. A peg too thin for the sensor would have shown in
    none.
    """
    return bool((plugged & stands).sum() > (plugged & no_peg).sum())


def _own_peg_stands(peg: np.ndarray, holes: np.ndarray, eye: np.ndarray, height: float, radius: float, any_open: np.ndarray) -> np.ndarray:
    """In which holes one camera's depth sensor shows a peg that can only be the
    hole's own: (9,) bool. ``peg`` is the camera's reading (``standing_pegs``),
    ``eye`` the point of the board top below the camera, ``height`` the camera's
    height above it, and ``any_open`` says which holes are seen open at this
    instant. A hole nearer the camera that is not seen open may hold a tall peg,
    which shows where this hole's peg would."""
    reached = (_peg_stretch_reached(holes, eye, height, radius) & ~any_open[None, :]).any(axis=1)
    return (peg == 1) & ~reached


def _peg_stretch_reached(holes: np.ndarray, eye: np.ndarray, height: float, radius: float) -> np.ndarray:
    """Whether a peg of the tallest make, standing in hole j, would show on the
    stretch of board where the peg of hole i is looked for (``standing_pegs``):
    (9, 9) bool, [i, j]. ``eye`` is the point of the board top below the camera
    and ``height`` the camera's height above it."""
    away = holes - eye
    distance = np.linalg.norm(away, axis=1)
    away = away / np.maximum(distance, 1e-9)[:, None]
    stretch = holes + away * (RAISED_M * distance / (height - RAISED_M))[:, None]  # where each hole's stretch begins
    offset = stretch[:, None, :] - holes[None, :, :]
    along = np.einsum("ijc,jc->ij", offset, away)
    beside = np.abs(offset[..., 1] * away[None, :, 0] - offset[..., 0] * away[None, :, 1])
    reach = PEG_MAX_ABOVE_BOARD_M * distance / (height - PEG_MAX_ABOVE_BOARD_M)
    reached = (beside < 2.0 * radius) & (along > 0.0) & (along < reach[None, :])
    np.fill_diagonal(reached, False)
    return reached


# ---------------------------------------------------------------------------
# From readings to events
# ---------------------------------------------------------------------------


@dataclass
class Run:
    """A stretch of time over which one hole was read as empty, or as filled."""

    filled: bool
    first: float
    last: float
    members: list[int]  # indices of the readings in it


def state_runs(times: np.ndarray, codes: np.ndarray, min_duration: float = MIN_STATE_S) -> list[Run]:
    """Group one hole's readings into runs of "empty" and "filled".

    "Cannot tell" readings do not end a run: empty, hidden, empty is one empty run.
    A reading counts only if the same state was read again within ``min_duration``
    of it, with no other state read in between. Otherwise a single reading, in a
    stretch that cannot be read, would begin a run long before the state was
    there. An arm leaving the board can show in one depth image where a peg
    would, and the hole behind it would be taken to be filled from then until
    its peg went in. A run shorter than ``min_duration`` is dropped as a
    misreading, and the runs it separated are joined.
    """
    known = np.nonzero(codes != _UNKNOWN)[0]
    again = (np.diff(times[known]) <= min_duration + 1e-9) & ((codes[known][1:] == _EMPTY) == (codes[known][:-1] == _EMPTY))
    twice = np.zeros(len(known), dtype=bool)
    twice[1:] |= again
    twice[:-1] |= again
    runs: list[Run] = []
    for i in known[twice]:
        filled = bool(codes[i] != _EMPTY)
        if runs and runs[-1].filled == filled:
            runs[-1].last = float(times[i])
            runs[-1].members.append(int(i))
        else:
            runs.append(Run(filled, float(times[i]), float(times[i]), [int(i)]))
    kept: list[Run] = []
    for run in runs:
        if run.last - run.first < min_duration - 1e-9:
            continue
        if kept and kept[-1].filled == run.filled:
            kept[-1].last = run.last
            kept[-1].members.extend(run.members)
        else:
            kept.append(run)
    return kept


@dataclass
class Change:
    """One hole going from empty to filled or back, as the readings bound it."""

    hole: int
    kind: str  # "insert" or "remove"
    earliest: float  # last reading of the old state that can be relied on
    latest: float  # first reading of the new state that can be relied on
    last_old: float  # last reading of the old state of any kind
    first_new: float  # first reading of the new state of any kind
    hand_stayed: bool  # the peg was never seen in the hole with the hand away
    before: list[int]  # readings of the old state
    after: list[int]  # readings of the new state


def hole_changes(hole: int, times: np.ndarray, codes: np.ndarray) -> list[Change]:
    """The insertions and removals at one hole, from its readings.

    An "empty" reading can always be relied on: the open hole was seen, or bare
    board where its peg would be. A "filled" reading taken while a hand was
    within reach of the hole cannot bound an event, because a peg whose tip
    rests in the mouth of the hole hides it too. So the span of an insertion
    ends at the first "filled" with the hand away, and the span of a removal
    starts at the last one. If the peg was never seen with the hand away, all
    that is known is that it went in before the last time the hole was seen
    plugged and came out after the first time.
    """
    changes = []
    runs = state_runs(times, codes)
    for old, new in zip(runs[:-1], runs[1:]):
        peg = new if new.filled else old
        settled = [i for i in peg.members if codes[i] == _FILLED]
        if new.filled:
            earliest, latest = old.last, float(times[settled[0]]) if settled else new.last
        else:
            earliest, latest = float(times[settled[-1]]) if settled else old.first, new.first
        changes.append(Change(hole, "insert" if new.filled else "remove", earliest, latest, old.last, new.first,
                              not settled, old.members, new.members))
    return changes


def untouched(times: np.ndarray, codes: np.ndarray, held: np.ndarray) -> list[int]:
    """Readings of one hole that would mean a peg came out and went back in, or
    went in and came out again, while nothing was within reach of the hole.

    ``held`` is, reading by reading, whether something that could hold a peg
    was within reach of the hole (``Observation.held``). A peg does not move on
    its own. Take a stretch of one state between two stretches of the other,
    from the last reading of the state before to the first of the state after.
    If nothing came within reach during it, it was misread. When a camera is
    knocked, the board appears for a moment away from where the holes are
    searched for, and seated pegs can read as gone. The readings of such a
    stretch are returned, to be discarded. This applies
    only to stretches no longer than a knocked camera shakes (MISREAD_MAX_S). A
    longer stretch is left as it was read, because a hand that was not tracked,
    and that the depth sensor did not show either, may have put a peg in and
    taken it out again.
    """
    codes, out = codes.copy(), []
    while True:
        runs = state_runs(times, codes)
        wrong = next((during.members for before, during, after in zip(runs, runs[1:], runs[2:])
                      if after.first - before.last <= MISREAD_MAX_S and not held[(times >= before.last) & (times <= after.first)].any()), None)
        if wrong is None:
            return out
        codes[wrong] = _UNKNOWN
        out += wrong


def blind_gaps(times: np.ndarray, codes: np.ndarray, start: float, end: float) -> list[tuple[float, float]]:
    """Stretches in which a peg may have been in one hole without being counted.

    Between two sightings of the hole empty, a peg may have been put in and taken
    out again unseen if the hole could not be read for longer than BLIND_GAP_S.

    The start and the end of the recording need less time. At the start, a peg
    already in the hole only had to be taken out. At the end, a peg only had to
    be put in. There, any unread stretch longer than MIN_STATE_S next to a
    sighting of the hole empty counts.

    Other unread stretches are not returned. A stretch between "empty" and
    "filled" holds an event, whose own time span already shows how long the hole
    was out of sight. A stretch next to a sighting of the hole filled hides at
    most a peg taken out and put back.
    """
    runs = state_runs(times, codes)
    known = sorted(i for run in runs for i in run.members)
    if not known:
        return [(start, end)] if end - start > MIN_STATE_S else []
    empty = np.zeros(len(times), dtype=bool)
    for run in runs:
        empty[run.members] = not run.filled
    gaps = [(float(times[a]), float(times[b])) for a, b in zip(known[:-1], known[1:])
            if empty[a] and empty[b] and times[b] - times[a] > BLIND_GAP_S]
    if empty[known[0]] and times[known[0]] - start > MIN_STATE_S:
        gaps.append((start, float(times[known[0]])))
    if empty[known[-1]] and end - times[known[-1]] > MIN_STATE_S:
        gaps.append((float(times[known[-1]]), end))
    return sorted(gaps)


def _joints_at(skeleton: Skeleton3D, t: float) -> np.ndarray:
    """World positions (n, 3) of every hand joint tracked at time ``t``."""
    if not skeleton.hands:
        return np.zeros((0, 3))
    k = int(np.argmin(np.abs(skeleton.time - t)))
    joints = np.concatenate([hand.xyz[k] for hand in skeleton.hands])
    return joints[np.isfinite(joints).all(axis=1)]


def read_board(scene: TableScene, skeleton: Skeleton3D, board: Board) -> list[Observation]:
    """Observe the board through the whole recording, in time order.

    The board is followed outward from the instant at which it was found, forward
    to the end and backward to the start. A board that is knocked while too few
    of its holes show is lost until it is found again later in the sweep. The
    readings lost in between are then repeated from that side, starting from the
    pose found there and working back to the knock.

    After that, every camera frame is also read in two kinds of stretch:

    * around each change of a hole, so that the change is timed as closely as
      the cameras saw it;
    * while a hole stays out of sight with a hand at it, because a clear view
      may last no longer than the step between two readings.
    """
    start, end = _time_span(scene)
    instants = np.arange(start, end, READ_STEP_S)
    anchor = int(np.argmin(np.abs(instants - board.found_at)))
    seen: dict[float, Observation] = {}
    for sweep in ([float(t) for t in instants[anchor:]], [float(t) for t in instants[:anchor][::-1]]):
        last = seen.get(float(instants[anchor]))  # None at the start of the forward sweep
        for t in sweep:
            seen[t] = last = observe(scene, board, t, last, _joints_at(skeleton, t))
        n = 0
        while n < len(sweep):
            found = next((m for m in range(n, len(sweep)) if seen[sweep[m]].followed), None) if seen[sweep[n]].lost else n
            if found is None:
                break  # lost to the end of the sweep
            for m in range(found - 1, n - 1, -1):
                again = observe(scene, board, sweep[m], seen[sweep[m + 1]], _joints_at(skeleton, sweep[m]))
                if again.lost:
                    break  # reached the knock from this side
                seen[sweep[m]] = again
            n = found + 1

    cameras = {serial: scene.camera_position(serial) for serial in board.views}
    coarse = [seen[t] for t in sorted(seen)]
    times = np.array([o.time for o in coarse])
    states, _ = interpret(board, cameras, coarse)
    reference = scene.cameras[scene.rig.reference if scene.rig.reference in board.views else next(iter(board.views))]
    frame_times = reference.color_time + scene.rig.time_offset_s.get(reference.serial, 0.0)
    wanted = np.zeros(len(frame_times), dtype=bool)
    for hole in range(N_HOLES):
        for change in hole_changes(hole, times, states[:, hole]):
            near = (frame_times < change.last_old + CLOSE_READING_S) | (frame_times > change.first_new - CLOSE_READING_S)
            wanted |= near & (frame_times > change.last_old) & (frame_times < change.first_new)
    held = np.array([o.held for o in coarse])
    hidden = states == _UNKNOWN
    for i in np.nonzero((hidden[:-1] & hidden[1:] & (held[:-1] | held[1:])).any(axis=1))[0]:
        wanted |= (frame_times > times[i]) & (frame_times < times[i + 1])
    for t in frame_times[wanted]:
        if float(t) not in seen:
            nearest = coarse[int(np.argmin(np.abs(times - t)))]
            seen[float(t)] = observe(scene, board, float(t), nearest, _joints_at(skeleton, float(t)))
    return [seen[t] for t in sorted(seen)]


def peg_gap(tips: np.ndarray, foot: np.ndarray) -> np.ndarray:
    """How far each fingertip of ``tips`` (..., 3) is from the vertical line
    occupied by a peg standing in the hole at ``foot``, on the board top."""
    beside = np.linalg.norm(tips[..., :2] - foot[:2], axis=-1)
    above = np.clip(tips[..., 2] - foot[2], 0.0, PEG_MAX_ABOVE_BOARD_M)
    return np.hypot(beside, tips[..., 2] - foot[2] - above)


def hand_at_peg(skeleton: Skeleton3D, foot: np.ndarray, t0: float, t1: float, slack: float) -> dict | None:
    """Which hand's fingertips came closest to a peg position between two instants.

    ``foot`` is the hole's position on the board top. Distances are measured to
    the vertical line a peg in it occupies (``peg_gap``). Returns None if no
    fingertip came within HELD_PEG_REACH_M. Otherwise returns the hand's index,
    how close it came, and each visit of its fingertips to the peg. A visit runs
    from the first to the last instant at which they were within ``slack`` of
    that closest approach, without going away for longer than MIN_STATE_S in
    between.
    """
    best = None
    inside = (skeleton.time >= t0) & (skeleton.time <= t1)
    times = skeleton.time[inside]
    for index, hand in enumerate(skeleton.hands):
        gap = peg_gap(hand.xyz[inside][:, list(FINGERTIPS)], foot)
        if not np.isfinite(gap).any():
            continue
        with missing_is_fine():
            nearest = np.nanmin(gap, axis=1)
        closest = float(np.nanmin(nearest))
        if closest < HELD_PEG_REACH_M and (best is None or closest < best["gap"]):
            at_peg = times[np.nan_to_num(nearest, nan=np.inf) <= closest + slack]
            visits = [(float(visit[0]), float(visit[-1])) for visit in np.split(at_peg, np.flatnonzero(np.diff(at_peg) > MIN_STATE_S) + 1)]
            best = {"hand": index, "gap": closest, "visits": visits}
    return best


def _event(change: Change, foot: np.ndarray, radius: float, skeleton: Skeleton3D, states: np.ndarray,
           views: dict[str, np.ndarray]) -> tuple[Event, tuple[float, float] | None]:
    """Turn one change of a hole into an event with its time, hand and support.

    ``foot`` is the hole's position on the board top and ``radius`` that of a
    hole. Also returns the time span in which the fingers that moved the peg
    were at the hole, or None if that is not known.
    """
    hand = hand_at_peg(skeleton, foot, change.earliest, change.latest, slack=2.0 * radius)
    watched = change.first_new - change.last_old <= WATCHED_CHANGE_S
    # The hand gives the time if it was at the hole once within the span. If it
    # came more than once, it is not known on which visit the peg moved, unless
    # the hole was watched as it changed. In that case the fingers at the hole
    # when it stopped showing empty are the ones that brought the peg, and the
    # fingers at it when it began to show empty are the ones that took the peg
    # away.
    visits = [] if hand is None else hand["visits"]
    at_hole = visits[0] if len(visits) == 1 else None
    if len(visits) > 1 and watched:
        slack = (MIN_STATE_S, 0.0) if change.kind == "insert" else (0.0, MIN_STATE_S)
        at_hole = next((visit for visit in visits if visit[0] - slack[0] <= change.first_new <= visit[1] + slack[1]), None)
    if change.kind == "insert" and at_hole is not None and not change.hand_stayed:
        # A peg is in its hole when the fingers that brought it let go of it.
        time, timed_by = at_hole[1], "the fingers leaving the peg in the hole"
    elif watched:
        time, timed_by = 0.5 * (change.last_old + change.first_new), "the hole was seen changing"
    elif at_hole is not None:
        # The hole was hidden while it changed. The peg goes in as the fingers
        # arrive at the hole and comes out as they leave it.
        time, timed_by = at_hole[0] if change.kind == "insert" else at_hole[1], "the fingers at the hole"
    else:
        time, timed_by = 0.5 * (change.earliest + change.latest), "the middle of the time span"
    time = float(np.clip(time, change.earliest, change.latest))
    placed = timed_by != "the middle of the time span"

    # A camera is a witness when it read both states itself, and read the peg
    # with no hand within reach. A reading taken while a hand is at the hole
    # proves nothing.
    old, new = (_EMPTY, _FILLED) if change.kind == "insert" else (_FILLED, _EMPTY)
    hole = states[:, change.hole]
    witnesses = []
    for serial, codes in views.items():
        counts = [int(((codes[members, change.hole] == state) & (hole[members] == state)).sum())
                  for members, state in ((change.before, old), (change.after, new))]
        if min(counts) >= WITNESS_READINGS:
            witnesses.append(serial)
    flags = []
    if len(views) >= 2 and len(witnesses) < 2 and not change.hand_stayed:
        flags.append("seen by one camera only")
    if change.hand_stayed:
        flags.append("the hand stayed at the hole: a peg not let go, or fingers lying over the hole")
    if hand is None:
        flags.append("no hand was tracked at the hole")
    if not placed:
        flags.append("hidden while it happened; only the time span is known")
    side = skeleton.hands[hand["hand"]].side if hand is not None else None
    event = Event(
        kind=change.kind, time=round(time, 3), earliest=round(change.earliest, 3), latest=round(change.latest, 3),
        site=change.hole,
        confidence=INFERRED if change.hand_stayed or not placed else CONFIRMED if len(witnesses) >= 2 else SINGLE,
        hand=side if side in ("left", "right") else None,
        evidence={"seen_by": witnesses, "timed_by": timed_by,
                  "hand_index": None if hand is None else hand["hand"],
                  "hand_gap_mm": None if hand is None else round(1000.0 * hand["gap"], 1)},
        flags=flags,
    )
    return event, at_hole


def fingers_taken_for_pegs(found: dict[int, list[tuple]], skeleton: Skeleton3D) -> list[tuple[int, list[int]]]:
    """Readings of a hole as filled that were a hand busy at another hole: (hole,
    the readings).

    ``found`` holds, for each hole, its changes in time order, each as (change,
    event, the time span in which the fingers were at the hole or None, the
    hole's position). A hand moves one peg at a time, and fingers lying low over
    an open hole read like a peg held in it. Suppose a hole reads filled only
    while a hand is within reach of it. Suppose also that, for all of that
    time, one hand stays within reach whose fingertips were, in the same
    stretch, at another hole where a peg was seen to go in or come out. Then
    what showed at the first hole was that hand and not a second peg.

    A peg that is put into a hole and pulled out again without being let go is
    different. The fingertips are at its own hole, and there is no peg event at
    another hole while it lasts, so its readings are kept.
    """
    busy = [(event, at_hole) for entries in found.values() for _, event, at_hole, _ in entries
            if at_hole is not None and event.confidence != INFERRED]
    fingers = []
    for hole, entries in found.items():
        for (went_in, _, _, foot), (came_out, _, _, _) in zip(entries[:-1], entries[1:]):
            if not (went_in.kind == "insert" and went_in.hand_stayed and came_out.hand_stayed):
                continue
            first, last = went_in.first_new, came_out.last_old
            during = (skeleton.time >= first) & (skeleton.time <= last)
            for event, (arrived, left) in busy:
                if event.site == hole or left < first or arrived > last or not during.any():
                    continue
                away = np.linalg.norm(skeleton.hands[event.evidence["hand_index"]].xyz[during] - foot, axis=2)
                if np.isfinite(away).any(axis=1).all() and (np.nan_to_num(away, nan=np.inf).min(axis=1) < HELD_PEG_REACH_M).all():
                    fingers.append((hole, went_in.after))
                    break
    return fingers


# ---------------------------------------------------------------------------
# The trial
# ---------------------------------------------------------------------------


def find_dish(tracks: list[np.ndarray], times: np.ndarray, events: list[Event], holes: np.ndarray, pitch: float,
              peg_thickness: float) -> dict | None:
    """Where the pegs are kept: the place the hands go to between holes.

    ``tracks`` holds, for each tracked hand, the (T, 2) path of its fingertips over
    the table, and ``events`` the peg events in time order. A peg that goes into a
    hole was fetched by the hand that put it there, and a peg that comes out is
    carried off by the hand that took it. So for an insertion that hand is
    followed back to the previous event, and for a removal forward to the next
    event. The farthest point of the trip is taken if it went more than a hole
    spacing beyond the outermost hole. The dish is placed at the median of these
    turning points, so that a trip elsewhere (after a dropped peg, for example)
    does not move it. The hand's path before the first event and after the last
    is left out, because the hand may have come from the patient's lap and gone
    back there.

    The dish reaches as far from its middle as the farthest of the turning
    points, plus a peg's thickness (``radius``). A turning point halfway from
    the dish's middle to the nearest hole, or farther, was a trip elsewhere and
    does not count. That halfway mark is where a hand has left the dish
    (``leave``), and the dish is not taken to reach beyond it. Returns None when
    fewer than three trips to the dish were seen.
    """
    center = holes.mean(axis=0)
    beyond = np.linalg.norm(holes - center, axis=1).max()
    turns = []
    for before, event, after in zip([None] + events[:-1], events, events[1:] + [None]):
        hand, other = event.evidence["hand_index"], before if event.kind == "insert" else after
        if hand is None or other is None:
            continue
        away = np.linalg.norm(tracks[hand] - center, axis=1)
        trip = np.nonzero((times > min(event.time, other.time)) & (times < max(event.time, other.time)) & np.isfinite(away))[0]
        if len(trip) and away[trip].max() > beyond + pitch:
            turns.append(tracks[hand][trip[np.argmax(away[trip])]])
    if len(turns) < 3:
        return None
    middle = np.median(np.array(turns), axis=0)
    from_middle = np.linalg.norm(np.array(turns) - middle, axis=1)
    leave = 0.5 * float(np.linalg.norm(holes - middle, axis=1).min())
    if (from_middle < leave).sum() < 3:
        return None
    return {"center": middle, "radius": min(leave, float(from_middle[from_middle < leave].max()) + peg_thickness), "leave": leave}


@dataclass
class Reach:
    """One stay of a hand over the dish."""

    entered: float  # when the hand came over the dish
    left: float  # the last moment it was seen there
    came_down: float  # when it first stopped coming down
    touches: list[tuple[float, float]]  # each time its fingertips were down at the pegs: from when, until when
    tracked_before: bool  # the hand was followed on its way to the dish, not first seen at it
    went_on: bool  # the hand went on to the board before it was next over the dish
    detour: bool  # the hand came here by way of somewhere off the board and the dish
    floor: float = np.nan  # the lowest height the fingertips stayed at on this visit to the dish
    stayed_at: float = np.nan  # how low the fingertips stayed after the hand came down (``lift_off``)
    came_back: bool = False  # before getting down there the hand rose well above it again
    lifted: float | None = None  # when the fingertips came up from there for the last time; None if not seen


def dips(heights: np.ndarray, floor: float, depth: float) -> list[tuple[int, int]]:
    """Each time a hand over the dish was down at the pegs: (first, last) sample.

    ``heights`` follow the hand's lowest fingertip through one stay over the
    dish, and ``floor`` is the lowest point the fingertips reached on that visit
    to the dish. The fingertips are down at the pegs while they are within
    ``depth`` of the floor. A hand that hovers over the dish and then comes down
    was at the pegs from the moment it came down, however it moved while it
    hovered. A hand that stays at one height was there throughout.
    """
    low = np.concatenate([[False], heights <= floor + depth, [False]])
    edges = np.flatnonzero(low[1:] != low[:-1])
    return [(int(first), int(after) - 1) for first, after in zip(edges[0::2], edges[1::2])]


def lowest_kept(heights: np.ndarray, samples: int) -> float:
    """The lowest height the fingertips stayed at for ``samples`` samples in a
    row: the smallest of the largest values of every such run. A sample far
    below its neighbors is a tracking error, not a place where the fingertips
    were."""
    if len(heights) < samples:
        return float(heights.min())
    return float(np.lib.stride_tricks.sliding_window_view(heights, samples).max(axis=1).min())


def end_of_descent(times: np.ndarray, heights: np.ndarray, slack: float) -> int:
    """Index at which a hand coming down over the dish first stops coming down.

    ``heights`` follow the hand's lowest fingertip. The reference is the time
    the hand takes to come down by ``slack`` (a peg's thickness) where it is
    quickest. From that point on, the hand has stopped at the first sample from
    which coming down by a further ``slack`` takes more than ARRIVAL_SLOWDOWN
    times as long, or never happens. A hand that sinks slowly after that, or
    goes down again later, does not count as still on its way. A hand that never
    comes down by ``slack`` was down when it arrived (index 0).
    """
    to_go_lower = np.full(len(times), np.inf)
    for i in range(len(times)):
        lower = np.nonzero(heights[i:] <= heights[i] - slack)[0]
        if len(lower):
            to_go_lower[i] = times[i + lower[0]] - times[i]
    if not np.isfinite(to_go_lower).any():
        return 0
    quickest = int(np.argmin(to_go_lower))
    return quickest + int(np.argmax(to_go_lower[quickest:] > ARRIVAL_SLOWDOWN * to_go_lower[quickest]))


def lift_off(times: np.ndarray, heights: np.ndarray, slack: float, samples: int, left_dish: bool) -> tuple[float | None, float, bool]:
    """When a hand that came down over the dish has let go of what it held, as
    far as its fingertips show it.

    ``heights`` follow the hand's lowest fingertip from the moment it came down
    (``end_of_descent``) to the end of its stay over the dish. ``left_dish`` is
    True if the stay ended with the hand leaving the dish, and False if the hand
    was lost from sight. The hand stays where it puts a peg down, which is the
    lowest height its fingertips held for ``samples`` samples in a row
    (STAYED_S). It has let go by the last time its fingertips come up from there
    by more than ``slack`` (a peg's thickness), or by the time it leaves the
    dish at that height.

    Returns three things:

    * that moment, or None if the hand was lost from sight before it was seen
      to come up;
    * the height it stayed at;
    * whether the hand went away from the pegs and came back. This is the case
      if, after coming down and before reaching the height where it stayed, it
      rose by more than CAME_BACK_PEGS times ``slack``, to more than that much
      above where it stayed. A hand that only kept going down from where it
      first stopped, such as one that pauses above the pile and then lowers the
      peg onto it, did not.
    """
    if len(heights) >= samples:
        kept = np.lib.stride_tricks.sliding_window_view(heights, samples).max(axis=1)
        reached = int(np.argmin(kept))
        stayed = float(kept[reached])
    else:
        reached, stayed = 0, float(heights.min())
    on_the_way = heights[:reached + 1]
    rose = on_the_way - np.maximum(np.minimum.accumulate(on_the_way), stayed)
    came_back = bool(rose.max() > CAME_BACK_PEGS * slack)
    last = int(np.flatnonzero(heights <= stayed + slack)[-1])
    if last < len(heights) - 1:
        return float(times[last]), stayed, came_back
    return (float(times[-1]) if left_dish else None), stayed, came_back


def reaches_into_dish(times: np.ndarray, tips: np.ndarray, dish: dict, holes: np.ndarray, peg_thickness: float) -> list[Reach]:
    """Every stay of one hand over the dish, in time order.

    ``tips`` are the hand's fingertips, (T, 5, 3), and ``holes`` (9, 2) the holes
    of the board.

    *Stays.* A stay begins when the middle of the fingertips comes over the
    dish. It ends when the middle has left the dish (see ``find_dish``) or is no
    longer tracked. Leaving has the wider limit because a hand busy with the
    pegs wanders a little from the place where it turns.

    After a stay the hand has gone on to the board (``went_on``) if, before it
    is next over the dish, the middle of its fingertips gets nearer to a hole
    than to the middle of the dish. Stays with no such trip between them are one
    visit to the dish. A hand that hovers there, feels for a peg, is lost from
    sight for a moment and comes down again has not been to the board.

    A hand comes to the dish by a detour (``detour``) if, since it was last at
    the board or over the dish, it was seen off the apparatus altogether:
    farther from the dish than a hole spacing beyond the farthest hole. It has
    been away, and if it carried a peg, it carried it elsewhere first.

    *At the pegs.* What the hand did over the dish is read from its lowest
    fingertip. A peg can only be touched where the pegs are. A fingertip resting
    on a peg that lies on the bottom of the dish is one peg's thickness above
    the lowest point the fingers can reach, and the tracked point lies inside
    the finger, higher still. The fingertips are therefore taken to be at the
    pegs when they are within two pegs' thickness of the lowest point they
    stayed at on the visit (``lowest_kept``, ``touches``).

    Where the pegs lie is known only from where the hand turned, and the first
    peg may lie beyond that place. So the fingertips also count as at the pegs
    when they were that low on the way in, within PEGS_BEYOND_REACH_M of the
    dish's reach. Farther out they count only if they stayed that low from there
    until the hand was over the dish. A hand that lay low on the table farther
    out and then lifted to reach in, such as one waiting beside the dish for the
    test to begin, was not at the pegs while it lay there.

    *Letting go.* A hand bringing a peg back cannot have let it go before it
    first stopped coming down in that stay (``came_down``). For a hand that
    slows down or pauses on its way to the dish, that moment depends on where
    the dish is taken to end. The hand has let go by the time its fingertips
    came up from where they stayed (``lift_off``: ``lifted``, ``stayed_at`` and
    ``came_back``).
    """
    with missing_is_fine():
        middle = np.nanmean(tips[..., :2], axis=1)
        lowest = np.nanmin(tips[..., 2], axis=1)
    from_middle = np.linalg.norm(middle - dish["center"], axis=1)
    at_board = np.linalg.norm(middle[:, None] - holes[None], axis=2).min(axis=1) < from_middle
    spacing = np.linalg.norm(holes[:, None] - holes[None], axis=2)
    off = from_middle > np.linalg.norm(holes - dish["center"], axis=1).max() + spacing[spacing > 0].min()
    over = (from_middle < dish["radius"]) & np.isfinite(lowest)
    near = (from_middle < dish["leave"]) & np.isfinite(lowest)
    by_pegs = from_middle < dish["radius"] + PEGS_BEYOND_REACH_M
    step = float(np.median(np.diff(times)))
    held, stayed = int(LOW_HELD_S / step) + 1, int(STAYED_S / step) + 1
    spans, last = [], -1
    for first in np.nonzero(over)[0]:
        if first <= last:
            continue  # still in the previous stay
        last = int(first)
        while last + 1 < len(times) and near[last + 1]:
            last += 1
        spans.append((int(first), last))
    stays, visit, before = [], [], -1
    for n, span in enumerate(spans):
        visit.append(span)
        following = spans[n + 1][0] if n + 1 < len(spans) else len(times)
        went_on = bool(at_board[span[1] + 1:following].any())
        if not went_on and n + 1 < len(spans):
            continue  # the visit continues with the next stay
        floor = min(lowest_kept(lowest[first:last + 1], held) for first, last in visit)
        for first, last in visit:
            height = lowest[first:last + 1]
            # The first descent runs up to the end of the first time the
            # fingertips were at the lowest point of this stay.
            arrived = dips(height, float(height.min()), 2.0 * peg_thickness)[0][1]
            down = end_of_descent(times[first:first + arrived + 1], height[:arrived + 1], peg_thickness)
            # The way in starts where the hand came within reach of where the pegs
            # may lie, or farther out if it came in low along the table.
            way_in = slid = first
            while way_in > 0 and near[way_in - 1] and by_pegs[way_in - 1]:
                way_in -= 1
            while slid > 0 and near[slid - 1] and lowest[slid - 1] <= floor + 2.0 * peg_thickness:
                slid -= 1
            way_in = min(way_in, slid)
            at_pegs = [(way_in + a, way_in + b) for a, b in dips(lowest[way_in:last + 1], floor, 2.0 * peg_thickness)]
            touches = [(float(times[a]), float(times[b])) for a, b in at_pegs]
            low = min(first, at_pegs[0][0]) if at_pegs else first
            since = max(np.flatnonzero(at_board[:first]).max(initial=-1), before)
            # If the hand is still tracked after the stay, the stay ended with the hand leaving the dish.
            lifted, stayed_at, came_back = lift_off(times[first + down:last + 1], height[down:], peg_thickness, stayed,
                                                    last + 1 < len(times) and bool(np.isfinite(lowest[last + 1])))
            stays.append(Reach(entered=float(times[first]), left=float(times[last]), came_down=float(times[first + down]), touches=touches,
                               tracked_before=bool(low > 0 and np.isfinite(lowest[low - 1])),
                               went_on=went_on and (first, last) == span, detour=bool(off[since + 1:first].any()),
                               floor=floor, stayed_at=stayed_at, came_back=came_back, lifted=lifted))
            before = last
        visit = []
    return stays


def trips_for_pegs(hands: list[list[Reach]], after: float, before: float) -> list[tuple[Reach, list[tuple[float, float]]]]:
    """Each trip to the dish, between two instants, on which a hand had its
    fingertips down at the pegs.

    Returns, for each trip, the stay in which the fingertips were first down
    and every touch until the hand left for the board or went off the
    apparatus. ``hands`` holds the stays of each hand in time order. The trips
    are returned in the order of their first touch.
    """
    trips = []
    for reaches in hands:
        touched = None
        for reach in reaches:
            if reach.detour:
                touched = None
            touches = [touch for touch in reach.touches if after < touch[0] < before]
            if touches and touched is None:
                touched = []
                trips.append((reach, touched))
            if touches:
                touched.extend(touches)
            if reach.went_on:
                touched = None
    return sorted(trips, key=lambda trip: trip[1][0][0])


def last_return(reaches: list[Reach], removes: list[Event], before: float) -> tuple[Reach | None, Event | None]:
    """The stay over the dish in which the last peg came back.

    ``removes`` are the removals that emptied the board, one for each hole,
    ``reaches`` the stays over the dish in time order, and ``before`` bounds the
    attempt. The last peg comes back after the last removal.

    A removal that was seen, or timed by the hand, has a known time. The stay
    taken is the first one entered after the latest of these times.

    A removal that happened out of sight is known only to lie in a time span,
    which may extend past that time. Pegs go back one at a time, so the peg that
    came out last went back last. The stay taken is then the first one entered
    after the hole was seen open or, if there is none, the last one entered
    since that span began.

    Returns the stay, or None if there is none, and the unseen removal that
    widened the choice, or None.
    """
    timed = max((e.time for e in removes if e.confidence != INFERRED), default=-np.inf)
    unseen = max((e for e in removes if e.confidence == INFERRED and e.latest > timed), key=lambda e: e.latest, default=None)
    if unseen is None:
        return next((reach for reach in reaches if timed <= reach.entered <= before), None), None
    since = [reach for reach in reaches if max(timed, unseen.earliest) <= reach.entered <= before]
    seen_open = next((reach for reach in since if reach.entered >= unseen.latest), None)
    return seen_open or (since[-1] if since else None), unseen


def let_go(release: Reach, fetched: list[Reach], peg_thickness: float, took_next: bool) -> tuple[float | None, str | None]:
    """When the hand that brought the last peg back let go of it, if its
    fingertips show that. Otherwise None and the reason they do not.

    ``release`` is the stay over the dish in which the peg came back.
    ``fetched`` are the attempt's earlier stays in which the fingertips got down
    to the pegs, which show how high the pegs lie. A hand that puts the peg down
    among the others lets go of it where it stays, and has done so when its
    fingertips come up from there (``lift_off``). That moment is not seen when:

    * the hand took a peg along when it left (``took_next``). That peg is the
      first of another attempt, picked up after the hand let go of the last one;
    * the hand rose away from the pegs and came back;
    * no earlier stay of the attempt shows how high the pegs lie;
    * its fingertips stayed more than ABOVE_PEGS pegs' thickness above the level
      where they got down to the pegs in those earlier stays. It then held the
      peg above the pile, standing on it or ready to drop;
    * the hand was lost from sight while it was down there.
    """
    if took_next:
        return None, "the hand took the first peg of the next attempt from the dish before it left"
    if release.came_back:
        return None, "the hand rose away from the pegs and came back to them"
    if not fetched:
        return None, "the hand was not seen getting down to the pegs earlier in the attempt, which would show how high they lie"
    if release.stayed_at > float(np.median([reach.floor for reach in fetched])) + ABOVE_PEGS * peg_thickness:
        return None, "the fingertips stayed above the other pegs, where a peg can be held or let fall at any moment"
    if release.lifted is None:
        return None, "the hand was lost from sight before its fingertips came up from the pegs"
    return release.lifted, None


def _stayed(event: Event) -> bool:
    """The peg of this event was never seen in its hole with the hand away."""
    return any("stayed" in flag for flag in event.flags)


def split_attempts(events: list[Event], already_in: int, returned) -> list[list[Event]]:
    """Divide the peg events, in time order, into attempts at the test.

    An attempt is over when the board has been emptied and the last peg has gone
    back to the dish. The next insertion begins a new one. ``already_in`` is the
    number of pegs in the board when the recording starts, and ``returned(t0, t1)``
    says whether the hand went to the dish between two instants. A peg that is
    pulled out and put straight back does not end an attempt, even if it was the
    only one in the board. An insertion whose peg was never seen in its hole
    with the hand away does not begin an attempt either, because that is too
    little evidence of a new try at the test.
    """
    attempts: list[list[Event]] = [[]]
    in_board, emptied_at = already_in, None
    for event in events:
        if event.kind == "insert":
            if emptied_at is not None and returned(emptied_at, event.time) and not _stayed(event):
                attempts.append([])
            emptied_at = None
            in_board += 1
        else:
            in_board = max(0, in_board - 1)
            emptied_at = event.time if in_board == 0 else None
        attempts[-1].append(event)
    return [attempt for attempt in attempts if attempt]


def scored_attempt(attempts: list[list[Event]], done: list[tuple[int, int]], said_start: float | None, said_end: float | None) -> int:
    """Which attempt is reported as the trial: its index in ``attempts``.

    ``done`` gives, for each attempt, how many holes it filled and how many it
    emptied again (``one_per_hole``), leaving out pegs that another person's hand
    put in or took out.

    With no entry from the clinician, it is the last attempt in which all nine
    pegs went in and came out. A practice run before the test, or a peg put in
    and taken out again after it, is not the test. If no attempt got that far,
    it is the one that got furthest: the most holes filled, then the most
    emptied again, and the later of two that got equally far.

    An end entered by the clinician selects the last attempt that had begun by
    then, meaning one in which a peg had gone into a hole. That is the attempt
    under way at that moment or, between two attempts, the earlier one. If none
    had begun by then, it is the first attempt. The
    first peg event is used rather than the first touch of a peg, because the
    first peg of an attempt goes into a hole after the hand has brought the last
    peg of the previous attempt back to the dish, while its first touch of a peg
    may come before that.

    A start alone selects the first attempt in which a peg went in or came out
    after it. A start set while the hand brings the last peg of an attempt back
    to the dish is meant for the next attempt. If no peg moved after the start,
    it is the last attempt.
    """
    if said_end is not None:
        begun = [n for n, attempt in enumerate(attempts) if attempt and attempt[0].time <= said_end]
        return begun[-1] if begun else 0
    if said_start is not None:
        going = [n for n, attempt in enumerate(attempts) if attempt and attempt[-1].time > said_start]
        return going[0] if going else len(attempts) - 1
    complete = [n for n, holes in enumerate(done) if holes == (N_HOLES, N_HOLES)]
    return complete[-1] if complete else max(range(len(attempts)), key=lambda n: (*done[n], n))


def _site_states(times: np.ndarray, codes: np.ndarray, end: float) -> list[list]:
    """One hole's state over time as [from, to, state] stretches for the timeline.

    Readings that were dropped as too brief to be real show as "cannot tell".
    """
    label = np.full(len(times), UNKNOWN, dtype=object)
    for run in state_runs(times, codes):
        label[run.members] = FILLED if run.filled else EMPTY
    stretches: list[list] = []
    for i, t in enumerate(times):
        if stretches and stretches[-1][2] == label[i]:
            continue
        if stretches:
            stretches[-1][1] = round(float(t), 3)
        stretches.append([round(float(t), 3), round(end, 3), str(label[i])])
    return stretches


def _working_hand(events: list[Event]) -> int | None:
    """Index of the tracked hand that was at the holes for the most events."""
    used = [e.evidence["hand_index"] for e in events if e.evidence["hand_index"] is not None]
    return max(set(used), key=used.count) if used else None


def _why_not_counted(time: float, trial: Trial) -> str:
    """Why a peg event at ``time`` outside the scored attempt (``trial``) is not
    counted: it came before the timed part or after it, or, if that end of the
    timed part was not found, it belongs to another attempt."""
    if trial.start is not None and time < trial.start:
        return BEFORE_START
    if trial.end is not None and time > trial.end:
        return AFTER_END
    return OTHER_ATTEMPT


def one_per_hole(events: list[Event], began_with: list[int]) -> tuple[list[Event], list[Event], dict[int, str]]:
    """The insertions and removals that are items of the score, one of each per hole.

    ``events`` are the peg events of the scored attempt in time order, and
    ``began_with`` the holes that held a peg when it began. A board has nine
    holes. What counts is how many of them were filled and emptied again, not
    how often something happened at them. A peg pushed into the mouth of its
    hole and lifted out again before it was seated still fills the hole only
    once.

    *Insertions.* The insertion that counts is the one whose peg stayed. That
    is the last one at its hole up to the moment the board first held the
    largest number of pegs it ever held at once (all nine, in a completed
    test). A peg seen in its hole only while the hand stayed at it was lifted
    out again, or was not there. It neither stays nor fills the board, and it
    counts only at a hole where nothing else was seen going in. A hole first
    filled after that moment counts its last insertion. A hole that held a peg
    when the attempt began counts that peg and no insertion.

    *Removals.* The removal that counts is the last one at its hole of a peg
    seen in it with the hand away. If no peg was seen in the hole with the hand
    away, the hole's last removal counts. No removal counts at a hole that holds
    a peg again at the end. Fingers lying over a hole that was already emptied, as
    when a hand rests on the board after the test, take no peg out of it.

    Returns the insertions and the removals that count, in time order, and for
    every other event (by ``id``) why it does not count.
    """
    in_board, most, full_at = set(began_with), len(began_with), -np.inf
    for event in events:
        if not _stayed(event):
            (in_board.add if event.kind == "insert" else in_board.discard)(event.site)
            if len(in_board) > most:
                most, full_at = len(in_board), event.time
    inserts, removes = {}, {}
    for hole in {e.site for e in events}:
        own = [e for e in events if e.site == hole]
        put_in = [e for e in own if e.kind == "insert"]
        seated = [e for e in put_in if not _stayed(e)]
        if hole not in began_with and put_in:
            inserts[hole] = ([e for e in seated if e.time <= full_at] or seated or put_in)[-1]
        if own[-1].kind == "remove":
            taken_out = [e for e in own if e.kind == "remove"]
            removes[hole] = ([e for e in taken_out if not _stayed(e)] or taken_out)[-1]
    counted = {id(e) for e in [*inserts.values(), *removes.values()]}
    refilled = {e.site for e in events if e.kind == "remove" and e.site not in removes}
    why = {id(e): PUT_BACK if e.kind == "remove" and e.site in refilled else SAME_HOLE for e in events if id(e) not in counted}
    return sorted(inserts.values(), key=lambda e: e.time), sorted(removes.values(), key=lambda e: e.time), why


def _count(pegs: list[Event], already: int, two_cameras: bool, reasons: list[str]) -> Value:
    """A count of pegs, one for each event in ``pegs`` and ``already`` more, with
    a status that reflects how they were seen."""
    reasons = list(reasons)
    single = sum("seen by one camera only" in e.flags for e in pegs)
    stayed = sum(_stayed(e) for e in pegs)
    hidden = sum(e.confidence == INFERRED and not _stayed(e) for e in pegs)
    if not two_cameras:
        reasons.append(ONE_CAMERA)
    elif single:
        reasons.append(f"{single} of {len(pegs)} were seen by one camera only.")
    if stayed:
        reasons.append(f"{stayed} of {len(pegs)} were seen only with the hand at the hole, where fingers lying over a hole can look like a peg.")
    if hidden:
        reasons.append(f"{hidden} of {len(pegs)} happened out of sight; only the time span in which each happened is known.")
    return Value(float(len(pegs) + already), "pegs", ESTIMATED if reasons else MEASURED, reasons)


def _trial(inserts: list[Event], removes: list[Event], began_with: list[int], left_in: list[int], at_work: bool,
           reaches: list[list[Reach]], rim: list[list[Reach]], others: list[list[Reach]], after: float, before: float,
           no_dish: str | None, said: tuple[float | None, float | None], peg_thickness: float,
           next_peg: float | None) -> tuple[Trial, str | None, str | None, set[str]]:
    """The start, end and status of one attempt.

    Also returns, for the start and for the end, the reason it could not be seen
    or is uncertain (if any), and which of the two ("start", "end") depends on a
    choice the cameras could not make.

    Arguments:

    * ``inserts``, ``removes``: one event for each hole that had a peg put in,
      and taken out, in the attempt (``one_per_hole``).
    * ``began_with``: the holes already filled when the attempt begins.
      ``left_in``: those still filled when it ends.
    * ``at_work``: the recording stopped while a hand was still busy.
    * ``reaches``: for each hand that handled the pegs, its stays over the dish
      in time order. ``rim``: its stays at the dish, counted from where it came
      within the halfway mark to the board (the dish's ``leave``). ``others``:
      the stays over the dish of every other tracked hand. The attempt's own
      stays lie between ``after`` and ``before``.
    * ``no_dish``: why the dish could not be found, if it could not.
    * ``said``: the start and end the clinician entered, which override what was
      found.
    * ``peg_thickness``: the width of a hole of the board.
    * ``next_peg``: when the first peg of the next attempt went in, if there is one.

    The test starts with the first touch of a peg. The start is therefore taken
    from the first visit to the dish in which the fingertips got down to the
    pegs. This holds even if that peg did not reach the board (it was dropped or
    put back) and the first peg to enter a hole was fetched on a later visit.
    One hand is sometimes tracked in pieces, and a piece that was never at a hole
    is not among ``reaches``. If the hands that handled the pegs show no visit to
    the dish where there must have been one, the other hands are used: for the
    start, the last visit before the first peg went in; for the end, the first
    visit after the last peg came out.

    The test ends when the last peg is back in the dish. The end is therefore
    taken from the visit to the dish in which it came back: the moment the hand
    let go of it (``let_go``). If the fingertips do not show that moment, the end
    is when the hand came down over the dish, which is about when a peg dropped
    from above leaves the fingers. The result reports this if the hand stayed
    long enough for it to matter.

    How far the dish reaches is known only from where the hand turned for pegs
    (``find_dish``). The first peg may be taken, and the last let go, short of
    that, at the edge of the dish. If no hand comes over the dish before the
    first peg went in, the first touch is taken from the stays at the edge by the
    hands that handled the pegs. If no hand comes over the dish after the last
    peg came out, the test ends with the stay at the edge by the hand that took
    it out. Either case makes the time an estimate, and the result reports it. A
    hand seen over the dish takes precedence, even a different hand: a hand
    tracked in pieces may have its first piece end at the edge of the dish on the
    way in, before the peg was let go.
    """
    trial = Trial(None, None,
                  start_rule="first touch of the first peg: the fingertips getting down to the pegs in the dish for the first time",
                  end_rule="last peg back in the dish: the fingertips coming up from the pegs after bringing it, or, where that is not "
                           "seen, the hand coming down over the dish with it")
    start_reason = end_reason = None
    unsure: set[str] = set()
    if said[0] is not None:
        trial.start, trial.start_span, trial.start_source = float(said[0]), (float(said[0]), float(said[0])), "clinician"
    elif began_with:
        start_reason = (f"{len(began_with)} of the holes held a peg when {'it was' if len(began_with) == 1 else 'they were'} first read, "
                        "so the start of the test was not seen.")
    elif inserts:
        trips = trips_for_pegs(reaches, after, inserts[0].time)
        followed, at_edge = bool(trips), False
        if not followed:
            trips = trips_for_pegs(others, after, inserts[0].time)[-1:]
            if not trips:
                trips = trips_for_pegs(rim, after, inserts[0].time)
                followed = at_edge = bool(trips)
        if not trips:
            start_reason = no_dish or "The hand was not seen reaching into the dish before the first peg went in."
        else:
            reach, touches = trips[0]
            # The first peg was touched no earlier than the fingertips got down
            # to the pegs, and no later than they last left them before the
            # first peg went to a hole.
            trial.start, trial.start_span = round(touches[0][0], 3), (round(touches[0][0], 3), round(trips[-1][1][-1][1], 3))
            if not followed:
                unsure.add("start")
                start_reason = ("The hand that placed the first peg was not followed back to the dish. The start is taken from "
                                f"a hand seen at the pegs before that, at {trial.start:.1f} s.")
            elif len(trips) > 1:
                unsure.add("start")
                start_reason = (f"The hand went to the pegs {len(trips)} times before the first peg was in a hole. The test is taken "
                                f"to start with the first of these, at {trial.start:.1f} s.")
            elif touches[0][0] <= reach.entered and not reach.tracked_before:
                start_reason = "The hand was already at the pegs when it was first tracked, so the first touch may have been earlier."
            elif touches[-1][1] - touches[0][0] > SCORE_TOLERANCE_S:
                start_reason = (f"The hand was at the pegs for {touches[-1][1] - touches[0][0]:.1f} s before it took the first peg away. "
                                "The first touch is taken as the moment the fingertips got down to the pegs; "
                                "the cameras cannot tell whether it came later.")
            if at_edge:
                start_reason = " ".join(filter(None, ("The hand came only to the edge of the dish for the first peg, "
                                                      "and the first touch is taken from its stay there.", start_reason)))
    if said[1] is not None:
        trial.end, trial.end_span, trial.end_source = float(said[1]), (float(said[1]), float(said[1])), "clinician"
    elif removes and not left_in:
        returns, edge, elsewhere = (sorted((reach for stays in hands for reach in stays), key=lambda reach: reach.entered)
                                    for hands in (reaches, rim, others))
        release, unseen = last_return(returns, removes, before)
        followed, at_edge = release is not None, False
        if not followed:
            release, unseen = last_return(elsewhere, removes, before)
            if release is None:
                release, unseen = last_return(edge, removes, before)
                followed = at_edge = release is not None
        if release is None:
            end_reason = no_dish or "The hand was not seen bringing the last peg back to the dish."
        else:
            # How high the pegs lie is read from the attempt's earlier stays, not from what a hand did at the dish afterward.
            fetched = [reach for stays in reaches for reach in stays if reach.touches and after <= reach.entered < release.entered]
            # If no hand on any track came to the dish between this stay and the moment the first peg of the next
            # attempt went in, that peg was picked up during this stay.
            took_next = next_peg is not None and not any(release.left < reach.entered < next_peg for reach in returns + edge + elsewhere)
            lifted, unseen_why = let_go(release, fetched, peg_thickness, took_next)
            # The peg cannot have landed before the hand carrying it was over the
            # dish, or after the hand had gone.
            trial.end = round(release.came_down if lifted is None else lifted, 3)
            trial.end_span = (round(release.entered, 3), round(release.left, 3))
            if not followed:
                unsure.add("end")
                end_reason = ("The hand that took the last peg out was not followed to the dish. The end is taken from "
                              f"a hand seen over the dish after that, at {trial.end:.1f} s.")
            elif unseen is not None and any(unseen.earliest <= r.entered < release.entered for r in returns):
                end_reason = (f"The last peg came out unseen, between {unseen.earliest:.1f} s and {unseen.latest:.1f} s, and the hand "
                              "went to the dish more than once in that time. The last of those returns is taken to end the test.")
            elif release.detour:
                unsure.add("end")
                end_reason = ("After the last peg came out, the hand went off the board and the dish before it came to the dish, "
                              f"at {release.came_down:.1f} s. The peg is taken to have come back with it then.")
            elif not release.tracked_before:
                trial.end_span = (max(e.latest for e in removes), trial.end_span[1])
                end_reason = ("The hand was not followed on its way to the dish with the last peg, "
                              "so the peg may have been let go before the hand was seen there.")
            elif lifted is not None and lifted - release.came_down > SCORE_TOLERANCE_S:
                end_reason = (f"After bringing the last peg, the hand stayed down at the pegs for {lifted - release.came_down:.1f} s. "
                              "The peg is taken to have been let go as the fingertips came up from them, at the end of that time; "
                              "the cameras cannot tell whether it was let go earlier.")
            elif lifted is None and release.left - release.came_down > SCORE_TOLERANCE_S:
                end_reason = (f"After bringing the last peg, the hand stayed over the dish for {release.left - release.came_down:.1f} s. "
                              f"When it let go of the peg cannot be told: {unseen_why}. The peg is taken to have been let go as "
                              "the hand came down, at the start of that time.")
            if at_edge:
                end_reason = " ".join(filter(None, ("The hand came only to the edge of the dish with the last peg, "
                                                    "and the peg is taken to have been let go there.", end_reason)))

    # The pegs taken out are the ones that are counted. If a start set by the
    # clinician comes after some pegs went in, their removals still belong to the
    # timed part.
    filled = {e.site for e in inserts} | set(began_with)
    done = f"{len(filled)} placed, {len(removes)} taken out"
    # The attempt is over when the board is empty again, and either the last peg
    # was seen going back or nobody is at the board anymore.
    over = not left_in and (trial.end is not None or not at_work)
    if over and len(filled) == N_HOLES:
        trial.status, trial.progress = "completed", done
    elif over or not at_work:
        trial.status, trial.progress = "stopped early", done
    elif left_in or not removes:
        trial.status, trial.progress = "recording ended", done + " when the recording ended"
    else:
        trial.status, trial.progress = "recording ended", done + ", the last peg not seen back in the dish when the recording ended"
    return trial, start_reason, end_reason, unsure


def _dish_doubt(which: str, found: float | None, elsewhere: list[float | None]) -> str | None:
    """Why the hand does not fix the start or the end (``which``) found at ``found``.

    ``elsewhere`` are the moments found with the dish taken DISH_MARGIN_M smaller
    and larger. A reason is returned if, with either dish, the moment shifts by
    SCORE_TOLERANCE_S or more or is not found at all. Otherwise None is returned.
    A moment set by the clinician is the same with each dish. The moments are
    compared in whole milliseconds, as they are reported, so that a shift of
    exactly the tolerance counts regardless of floating-point error."""
    if found is None:
        return None
    shift_ms = max((round(1000 * t) - round(1000 * found) for t in elsewhere if t is not None), key=abs, default=0)
    what = [f"would come {abs(shift_ms) / 1000:.1f} s {'later' if shift_ms > 0 else 'earlier'}"] if abs(shift_ms) >= 1000 * SCORE_TOLERANCE_S else []
    what += ["would not be found"] if None in elsewhere else []
    if not what:
        return None
    moment = "when the hand first got down to the pegs" if which == "start" else "when the hand brought the last peg to the dish"
    return (f"How far the dish reaches is known only from where the hand turned for pegs; with the dish taken "
            f"{1000 * DISH_MARGIN_M:.0f} mm smaller or larger, the {which} of the test {' or '.join(what)}. So {moment} is uncertain.")


def _outcome(trial: Trial, start_reasons: list[str], end_reasons: list[str], unsure: set[str], doubts: list[str],
             inserts: list[Event]) -> Value:
    """The score: seconds from first touch to last peg in the dish, with its status.

    ``start_reasons`` and ``end_reasons`` are why the start and the end could not
    be seen or are uncertain. ``unsure`` names which of the two depends on a choice
    the cameras could not make. ``doubts`` are the other things that make the score
    uncertain (only one camera saw the hand; a hand recognized sometimes as the
    left and sometimes as the right). ``inserts`` holds one event for each hole
    that had a peg put in. A test that was not seen through to its end has no
    time. Why fewer pegs were counted than a full test has (holes that could not
    be read for part of the recording, pegs that another person's hand moved) is
    reported in notes."""
    timed = trial.start is not None and trial.end is not None and trial.end > trial.start
    if trial.status == "completed" and timed:
        # An unreliable value is shown with its first reason, so the reason that makes it unreliable goes first.
        first, then = (end_reasons, start_reasons) if unsure == {"end"} else (start_reasons, end_reasons)
        reasons = [*first, *then, *filter(None, doubts)]
        held = sum(_stayed(e) for e in inserts)
        if held:
            reasons.append(f"That all nine pegs were placed rests on {held} {'peg' if held == 1 else 'pegs'} that the cameras saw only with the hand at the hole.")
        return Value(round(trial.end - trial.start, 2), "s", UNRELIABLE if unsure else ESTIMATED if reasons else MEASURED, reasons)
    if timed and trial.start_source == trial.end_source == "clinician":
        return Value(round(trial.end - trial.start, 2), "s", ESTIMATED,
                     [f"Start and end were entered by the clinician; the cameras saw {trial.progress}."])
    if trial.status == "completed":
        missing = start_reasons if trial.start is None else end_reasons
        return Value.missing("s", missing[0] if missing else "The start or the end of the test was not seen.")
    if trial.status == "not found":
        return Value.missing("s", "No peg was seen in the board.")
    return Value.missing("s", f"The test was not seen through to its end: {trial.progress}.")


def _placing_time(trial: Trial, start_reasons: list[str], start_unsure: bool, inserts: list[Event], began_with: list[int]) -> Value:
    """Seconds from the start to the ninth hole being filled.

    This is the placing half of the test, which is still informative when not
    all pegs were taken out again. ``start_reasons`` say why the start is
    uncertain or was not seen, if either applies, and ``inserts`` hold one event
    for each hole that had a peg put in.

    The ninth peg is the one that went in last. A peg went in no later than it
    was first seen standing free, and no earlier than its hole was last seen
    empty. If the fingers that brought it were seen leaving it, it went in at
    that moment. They were at the hole once while it changed (``_event``), so
    that is when the peg was let go, however long the hand stayed near the
    board before the peg was seen standing free. A peg that went in out of
    sight, or under a hand that stayed near, may therefore have been the last
    one even though another is timed later. The board was full no earlier than
    the latest of the holes' earliest possible filling times, and no later
    than the latest of their latest possible filling times.
    """
    if trial.start is None or len(inserts) < N_HOLES:
        ever = len({e.site for e in inserts} | set(began_with))
        return Value.missing("s", f"Only {ever} of the nine holes were filled." if ever < N_HOLES
                             else (start_reasons[0] if start_reasons else "The start of the test was not seen."))
    let_go_seen = [e.evidence["timed_by"] == "the fingers leaving the peg in the hole" for e in inserts]
    earliest = max(e.time if seen else e.earliest for e, seen in zip(inserts, let_go_seen))
    latest = max(e.time if seen else e.latest for e, seen in zip(inserts, let_go_seen))
    ninth = [f"The moment the ninth peg went in is known only to within {latest - earliest:.1f} s."] if latest - earliest > SCORE_TOLERANCE_S else []
    # An unreliable value is shown with its first reason, so the reason that makes it unreliable goes first.
    reasons = ninth + start_reasons if latest - earliest > OPEN_SPAN_S and not start_unsure else start_reasons + ninth
    status = UNRELIABLE if start_unsure or latest - earliest > OPEN_SPAN_S else ESTIMATED if reasons else MEASURED
    return Value(round(float(np.clip(inserts[-1].time, earliest, latest)) - trial.start, 2), "s", status, reasons)


def seen_by_two(skeleton: Skeleton3D, dish: dict, t: float) -> bool:
    """Whether two cameras placed a fingertip that was at the dish at time ``t``."""
    k = int(np.argmin(np.abs(skeleton.time - t)))
    for hand in skeleton.hands:
        with np.errstate(invalid="ignore"):  # fingertips that are not tracked
            at_dish = np.linalg.norm(hand.xyz[k, list(FINGERTIPS), :2] - dish["center"], axis=1) < dish["leave"]
        if (at_dish & (hand.state[k, list(FINGERTIPS)] == TWO_VIEWS)).any():
            return True
    return False


def farthest_moved(times: np.ndarray, poses: list[Pose], holes: np.ndarray) -> float:
    """How far the board moved from where it was found.

    This is the farthest any hole of ``holes`` (9, 2) was moved by a pose that
    held for MIN_STATE_S. ``poses`` are the board's poses at the reading times
    ``times``, in time order.

    A pose read at a single instant does not establish where the board is, just
    as a single reading does not establish the state of a hole. A board lifted
    on one side, as happens when a stuck peg is pulled out and the board comes
    with it, shows its discs where a board lying flat would not be. For one
    reading it is then placed farther off than it lies once it has dropped
    back.
    """
    moved = np.array([np.linalg.norm(pose.apply(holes) - holes, axis=1).max() for pose in poses])
    held = [moved[(times >= t) & (times <= t + MIN_STATE_S + 1e-9)].min() for t in times if t + MIN_STATE_S <= times[-1] + 1e-9]
    return float(max(held, default=moved.max(initial=0.0)))


def _holes_named(holes: list[int]) -> str:
    """Holes as a clinician reads them, counted from 1: "hole 3", "holes 3 and 7"."""
    numbers = [str(site_number(hole)) for hole in sorted(holes)]
    if len(numbers) == 1:
        return f"hole {numbers[0]}"
    return "holes " + ", ".join(numbers[:-1]) + " and " + numbers[-1]


def _attempts_named(attempts: list[int]) -> str:
    """Attempts as the app numbers them, from 1: "attempt 2", "attempts 1 and 2"."""
    numbers = [str(n + 1) for n in attempts]
    if len(numbers) == 1:
        return f"attempt {numbers[0]}"
    return "attempts " + ", ".join(numbers[:-1]) + " and " + numbers[-1]


def analyze(scene: TableScene, skeleton: Skeleton3D, apparatus: dict, review: dict, rules: dict | None = None) -> TaskResult:
    """Read the test off the recording.

    ``rules`` holds the rules of the tests that a clinic can set. None of them
    concerns this test, whose only rule is that all nine pegs go in and come out.
    """
    board = Board.from_apparatus(apparatus)
    cameras = {serial: scene.camera_position(serial) for serial in board.views}
    observations = read_board(scene, skeleton, board)
    times = np.array([o.time for o in observations])
    states, views = interpret(board, cameras, observations)
    start, end = _time_span(scene)
    two_cameras = len(board.views) >= 2

    def changes_at(hole: int) -> list[tuple]:
        """The hole's changes, each with its event, the time span the fingers were at the hole, and the hole's position."""
        entries = []
        for change in hole_changes(hole, times, states[:, hole]):
            pose = observations[int(np.argmin(np.abs(times - change.latest)))].pose
            foot = np.append(board.center + pose.apply(board.holes)[hole], board.top)
            entries.append((change, *_event(change, foot, board.radius, skeleton, states, views), foot))
        return entries

    held = np.array([o.held for o in observations]).reshape(-1, N_HOLES)
    for hole in range(N_HOLES):
        states[untouched(times, states[:, hole], held[:, hole]), hole] = _UNKNOWN
    changes = {hole: changes_at(hole) for hole in range(N_HOLES)}
    for hole, readings in fingers_taken_for_pegs(changes, skeleton):
        states[readings, hole] = _UNKNOWN
        changes[hole] = changes_at(hole)
    events = sorted((event for entries in changes.values() for _, event, _, _ in entries), key=lambda e: e.time)
    runs = {hole: state_runs(times, states[:, hole]) for hole in range(N_HOLES)}
    already_in = [hole for hole, r in runs.items() if r and r[0].filled]

    # -- the hands, the dish and the attempts -----------------------------------
    # Every hand that was at a hole may have fetched or brought back a peg.
    hands = sorted({e.evidence["hand_index"] for e in events} - {None})
    tips = [hand.xyz[:, list(FINGERTIPS)] for hand in skeleton.hands]
    dish, every, rim, reaches, smaller_larger = None, {}, {}, {}, []
    no_dish = "No hand was tracked at the holes, so the first touch and the last return to the dish could not be timed."
    if hands:
        with missing_is_fine():
            tracks = [np.nanmean(tip[..., :2], axis=1) for tip in tips]
        dish = find_dish(tracks, skeleton.time, events, board.center + board.holes, board.pitch, 2.0 * board.radius)
        no_dish = ("The hand was seen going for pegs too few times to tell where they are kept, "
                   "so the first touch and the last return to the dish could not be timed.")
        if dish is not None:
            no_dish = None

            def stays_over(radius: float) -> dict[int, list[Reach]]:
                """The stays of every tracked hand over the dish, taken to reach ``radius`` from its middle."""
                return {index: reaches_into_dish(skeleton.time, tip, {**dish, "radius": radius}, board.center + board.holes, 2.0 * board.radius)
                        for index, tip in enumerate(tips)}

            every = stays_over(dish["radius"])
            smaller_larger = [stays_over(dish["radius"] - DISH_MARGIN_M), stays_over(min(dish["leave"], dish["radius"] + DISH_MARGIN_M))]
            reaches = {index: every[index] for index in hands}
            # The stays of the hands at the holes, counted from the halfway mark to
            # the board, for a last peg let go at the edge of the dish (``_trial``).
            rim = {index: reaches_into_dish(skeleton.time, tips[index], {**dish, "radius": dish["leave"]}, board.center + board.holes,
                                            2.0 * board.radius) for index in hands}

    # Without a dish to watch, an emptied board alone ends an attempt.
    attempts = split_attempts(events, len(already_in),
                              lambda t0, t1: dish is None or any(t0 <= r.entered <= t1 for stays in reaches.values() for r in stays))
    if not attempts and already_in:
        attempts = [[]]  # pegs were in the board throughout and none was moved
    at_work = (any(o.held.any() for o in observations if o.time > end - STILL_AT_WORK_S)
               or any(r.left > end - STILL_AT_WORK_S for stays in reaches.values() for r in stays))

    bounds: list[tuple[float, float]] = []  # per attempt, the time span that holds its reaches into the dish

    def trial_of(scored: list[Event], first: int, last: int, said: tuple[float | None, float | None],
                 over: dict[int, list[Reach]] | None = None) -> tuple[tuple, tuple]:
        """The result of ``_trial`` for the peg events ``scored``, which belong to the
        attempts ``first`` to ``last``.

        Also returns the pegs that count, the holes that held a peg at the start,
        and why each other event does not count. ``over`` holds the stays over the
        dish to use. By default these are the stays over the dish as found."""
        began_with = already_in if first == 0 else []
        inserts, removes, why = one_per_hole(scored, began_with)
        ended_as = {e.site: e.kind for e in scored}
        left_in = sorted({hole for hole in began_with if hole not in ended_as} | {hole for hole, kind in ended_as.items() if kind == "insert"})
        # The stays over the dish of every hand that was at a hole in these attempts,
        # and those of the other tracked hands. One hand is often tracked in pieces,
        # and each piece counts as a separate hand here.
        own = {e.evidence["hand_index"] for e in scored}
        stays, others = ([found for index, found in (every if over is None else over).items() if (index in own) == mine] for mine in (True, False))
        edge = [found for index, found in rim.items() if index in own]
        # A hand is still at work when the recording ends only for the last attempt, and only if the clinician did not end it.
        at_end = last == len(attempts) - 1 and at_work and said[1] is None
        return (_trial(inserts, removes, began_with, left_in, at_end, stays, edge, others, bounds[first][0], bounds[last][1], no_dish, said,
                       2.0 * board.radius, attempts[last + 1][0].time if last + 1 < len(attempts) else None),
                (inserts, removes, began_with, why))

    feet = {id(event): foot for entries in changes.values() for _, event, _, foot in entries}

    def by_another_person(event: Event, working: int | None) -> bool:
        """Whether a peg event was made by a hand that plainly belongs to another person (``made_by``), such as an
        examiner who helped. ``working`` is the patient's hand.

        Three things must hold: the hand at the hole plainly belongs to another person, the patient's hand was
        tracked at the moment of the event, and no hand that may be the patient's came within reach of the peg while
        it happened. The hand nearest to a peg need not be the one that moved it, and a patient's hand that was not
        tracked may have been at the peg while an examiner's hand steadied the board beside it."""
        if made_by(skeleton, event.evidence["hand_index"], working) != ANOTHER_PERSON:
            return False
        moment = int(np.argmin(np.abs(skeleton.time - event.time)))
        if not np.isfinite(skeleton.hands[working].xyz[moment, list(FINGERTIPS)]).all(axis=-1).any():
            return False
        inside = (skeleton.time >= event.earliest) & (skeleton.time <= event.latest)
        with missing_is_fine():
            return not any((peg_gap(hand.xyz[inside][:, list(FINGERTIPS)], feet[id(event)]) < HELD_PEG_REACH_M).any()
                           for index, hand in enumerate(skeleton.hands) if made_by(skeleton, index, working) != ANOTHER_PERSON)

    def by_others(scored: list[Event]) -> set[int]:
        """The peg events of ``scored`` (by ``id``) that another person's hand made. The hand at the holes most often
        in them is taken to be the patient's, as it is for what is scored."""
        working = _working_hand(scored)
        return {id(e) for e in scored if by_another_person(e, working)}

    # Each attempt is read as it would be if it were scored, without the pegs that
    # another person's hand put in or took out. An attempt completed only with
    # such help is then not mistaken for one the patient completed.
    trials, pegs, helped = [], [], []
    for n, attempt in enumerate(attempts):
        # An attempt's reaches into the dish come after the end of the previous attempt.
        after = start if n == 0 else trials[-1][0].end if trials[-1][0].end is not None else attempts[n - 1][-1].time
        bounds.append((after, end if n == len(attempts) - 1 else attempts[n + 1][0].time))
        helped.append(by_others(attempt))
        read, counted = trial_of([e for e in attempt if id(e) not in helped[-1]], n, n, (None, None))
        trials.append(read)
        pegs.append(counted)
    # Choose the attempt that is scored (``scored_attempt``). If the clinician set
    # the start or the end of the timed part, the stretch between the two is
    # scored, whichever attempts it covers. If only one of them was set, the other
    # is the one found for the attempt that the entry selects.
    said_start, said_end = review.get("trial_start_s"), review.get("trial_end_s")
    done = [(len({e.site for e in inserts} | set(began_with)), len(removes)) for inserts, removes, began_with, _ in pegs]
    chosen = scored_attempt(attempts, done, said_start, said_end) if attempts else 0
    scored, spanned, theirs = (attempts[chosen], [chosen], helped[chosen]) if attempts else ([], [chosen], set())
    if attempts and (said_start is not None or said_end is not None):
        auto, own = trials[chosen][0], attempts[chosen]
        low = float(said_start) if said_start is not None else auto.start if auto.start is not None else own[0].time if own else -np.inf
        high = float(said_end) if said_end is not None else auto.end if auto.end is not None else own[-1].time if own else np.inf
        scored = [e for e in events if low <= e.time <= high]
        spanned = [n for n, attempt in enumerate(attempts) if any(low <= e.time <= high for e in attempt)] or [chosen]
        theirs = by_others(scored)
        trials[chosen], pegs[chosen] = trial_of([e for e in scored if id(e) not in theirs], spanned[0], spanned[-1], (said_start, said_end))
    # The hand that did the test, taken to be the patient's, is the one at the holes
    # most often in what is scored.
    working = _working_hand(scored)
    own_events = [e for e in scored if id(e) not in theirs]
    if trials:
        trial, start_reason, end_reason, unsure = trials[chosen]
        inserts, removes, began_with, why = pegs[chosen]
        why |= dict.fromkeys(theirs, BY_ANOTHER_PERSON)
        # Find the start and the end again with the dish taken a little smaller
        # and larger. A moment that moves with the dish is less certain than it
        # looks.
        elsewhere = [trial_of(own_events, spanned[0], spanned[-1], (said_start, said_end), over)[0][0] for over in smaller_larger]
        doubts = {"start": _dish_doubt("start", trial.start, [t.start for t in elsewhere]),
                  "end": _dish_doubt("end", trial.end, [t.end for t in elsewhere])}
    else:
        trial, start_reason, end_reason, unsure = Trial(None, None, progress="no peg was seen in the board"), None, None, set()
        inserts, removes, began_with, why, doubts = [], [], [], {}, {"start": None, "end": None}
    # A moment that depends on a choice the cameras could not make is for the
    # clinician to check in the video. The check states what was found in the same
    # words as the score's reason (``check``). That the moment also shifts with the
    # dish's reach is reported with the score, or in a note if there is no score.
    moments = {"start": start_reason, "end": end_reason}
    asked = [check(moments[which], CHECK_MOMENT[which]) for which in ("start", "end") if which in unsure]
    said = {which: [reason for reason in (moments[which], doubts[which]) if reason] for which in ("start", "end")}
    # The holes that only another person's hand filled, or emptied, in what is scored.
    every_in, every_out, _ = one_per_hole(scored, began_with)
    lost_in, lost_out = ({e.site for e in found} - {e.site for e in kept} for found, kept in ((every_in, inserts), (every_out, removes)))
    lost = sorted(lost_in | lost_out)
    moved_by = " or ".join(what for what, holes in (("put in", lost_in), ("taken out", lost_out)) if holes).capitalize()
    # Every peg event is listed. Those that are not items of the score say why.
    in_trial = {id(e) for e in scored}
    for event in events:
        if id(event) in why or id(event) not in in_trial:
            event.evidence["counted"] = False
            event.evidence["why_not_counted"] = why.get(id(event)) or _why_not_counted(event.time, trial)
    # A moment timed by the hand can be checked only against a second camera's view of the hand.
    alone = [word for word, t, source in (("started", trial.start, trial.start_source), ("ended", trial.end, trial.end_source))
             if t is not None and source == "auto" and dish is not None and not seen_by_two(skeleton, dish, t)]
    one_view = "Only one camera saw the hand at the dish when the test {}, so that could not be checked against a second view."

    # -- the score and what goes with it --------------------------------------
    # A peg that was in a hole only while the hole could not be read was not
    # seen. Holes are counted, not events, so this matters only for a hole in
    # which no peg was counted.
    counted = {e.site for e in inserts} | set(began_with)
    gaps = {hole: blind_gaps(times, states[:, hole], start, end) for hole in range(N_HOLES) if hole not in counted}
    unread = [hole for hole, stretches in gaps.items() if stretches]
    blind = []
    if not any(runs.values()):
        blind.append("No hole could be read at any time in the recording.")
    elif unread:
        longest = max(b - a for hole in unread for a, b in gaps[hole])
        blind.append(f"No peg was seen in {_holes_named(unread)}, but for part of the recording (the longest stretch {longest:.1f} s) "
                     f"{'it' if len(unread) == 1 else 'they'} could not be read; a peg that stood there only then was not counted.")
    if any(runs.values()):
        already = [f"{len(began_with)} stood in the board when {'its hole was' if len(began_with) == 1 else 'their holes were'} first read."] if began_with else []
        counts = {"pegs_placed": _count(inserts, len(began_with), two_cameras, already + blind),
                  "pegs_removed": _count(removes, 0, two_cameras, blind)}
    else:
        counts = {"pegs_placed": Value.missing("pegs", blind[0]), "pegs_removed": Value.missing("pegs", blind[0])}
    counts["time_placing_s"] = _placing_time(trial, said["start"] + ([one_view.format("started")] if "started" in alone else []),
                                             "start" in unsure, inserts, began_with)
    # The test is done with one hand. A hand recognized sometimes as the left and
    # sometimes as the right is two hands, or one that the tracking mixed up with
    # the other.
    sides = [e.hand for e in inserts + removes if e.hand]
    two_sides = ("The hand at the pegs was recognized "
                 + " and ".join(f"as a {s} hand at {sides.count(s)} peg {'event' if sides.count(s) == 1 else 'events'}" for s in sorted(set(sides)))
                 + ". Either two hands took part or the tracking mixed them up.") if len(set(sides)) > 1 else None
    outcome = _outcome(trial, said["start"], said["end"], unsure, [one_view.format(" and ".join(alone)) if alone else None, two_sides], inserts)
    # If the hand taken as the patient's may be another person's, every scored value depends on that.
    who = who_did_the_test(skeleton, working, {e.evidence["hand_index"] for e in events} - {None}, "board")
    outcome, counts = bears_on(outcome, who), {key: bears_on(value, who) for key, value in counts.items()}

    # -- which hand, and what the clinician should know -----------------------
    # Anything that makes the score uncertain is reported with the score, and
    # becomes a separate note only if there is no score. Anything that cannot change
    # the score is a remark. Anything the clinician is asked to look at in the video
    # is a check.
    notes: list[str] = []
    remarks: list[str] = []
    checks = [check(who, ASK_WHO)] if who else []
    seen_hand = skeleton.hands[working].side if working is not None and skeleton.hands[working].side in ("left", "right") else None
    if two_sides:
        checks.append(check(two_sides, "Please check in the video."))
    moved = farthest_moved(times, [o.pose for o in observations], board.holes)
    # A board that moved and was followed needs no mention, unless it moved so
    # far that a hole could be mistaken for its neighbor.
    if moved > 0.5 * board.pitch:
        checks.append(check(f"The board was moved during the recording, by up to {1000 * moved:.0f} mm: more than half the way from one hole "
                            "to the next.", "Please check in the video that the holes drawn stay on the holes."))
    lost_s = sum(b.time - a.time for a, b in zip(observations[:-1], observations[1:]) if a.lost)
    if lost_s > BLIND_GAP_S:
        notes.append(f"For about {lost_s:.0f} s in all the board was not where it was expected, and its holes could not be read then.")
    if not two_cameras:
        notes.append(ONE_CAMERA)
    notes += blind
    if lost:
        notes.append(f"{moved_by} by another person's hand, plainly larger or smaller than the hand that did the test, and so not counted: "
                     f"{_holes_named(lost)}.")
    several = f"The recording holds {len(attempts)} attempts at the test; "
    if len(attempts) > 1 and said_start is None and said_end is None:
        # Say which attempt is reported, and why if it is not simply the last one.
        complete = [n for n, holes in enumerate(done) if holes == (N_HOLES, N_HOLES)]
        if len(complete) > 1:
            remarks.append(several + f"all nine pegs went in and came out in {_attempts_named(complete)}, and the last of these, "
                           f"attempt {chosen + 1}, is the one reported.")
        elif chosen < len(attempts) - 1 and complete:
            remarks.append(several + f"attempt {chosen + 1} is the one reported, the last in which all nine pegs went in and came out.")
        elif chosen < len(attempts) - 1:
            remarks.append(several + f"in none of them did all nine pegs go in and come out, and attempt {chosen + 1}, which got "
                           f"furthest ({trial.progress}), is the one reported.")
        else:
            remarks.append(several + f"attempt {chosen + 1} is the one reported.")
    elif len(attempts) > 1:
        taken = [n for n, attempt in enumerate(attempts) if any(id(e) in in_trial for e in attempt)]
        window = several + "the timed part set by the clinician takes in " + (_attempts_named(taken) if taken else "none of them") + "."
        # A time that runs from one attempt into the next is not the time of a single
        # try at the test, whichever of their pegs count.
        counting = [n for n in taken if any(id(e) in in_trial and id(e) not in why for e in attempts[n])]
        if len(counting) > 1:
            notes.append(window + f" Pegs of {_attempts_named(counting)} count in the score, and its time runs from one attempt into the next.")
        elif len(taken) > 1:
            notes.append(window + " Its time runs from one attempt into the next"
                         + (f", and only pegs of {_attempts_named(counting)} count in the score." if counting else "."))
        else:
            remarks.append(window)
    # A note does not repeat what a check already asks about a moment.
    unsaid = [" ".join(reason for reason in said[which] if reason not in outcome.reasons and not (which in unsure and reason == moments[which]))
              for which in ("start", "end")]
    notes += [note for note in dict.fromkeys(unsaid) if note]
    checks += asked

    found = dict(apparatus)
    found["moved_m"] = round(moved, 4)
    if dish is not None:
        center, top = dish["center"], round(board.top, 4)
        ring = [center + dish["radius"] * np.array([np.cos(a), np.sin(a)]) for a in np.linspace(0.0, 2.0 * np.pi, 25)]
        found["dish"] = {"center": [round(float(center[0]), 4), round(float(center[1]), 4), top], "radius_m": round(dish["radius"], 4)}
        found["display"] = {**apparatus["display"], "dish": [[round(float(x), 4), round(float(y), 4), top] for x, y in ring]}
    return TaskResult(
        task="9HPT", apparatus=found, events=events, trial=trial, outcome_label="Time to complete", outcome=outcome,
        counts=counts, working_hand=review.get("hand") or seen_hand, working_hand_index=working, notes=notes, remarks=remarks,
        checks=checks, site_states={hole: _site_states(times, states[:, hole], end) for hole in range(N_HOLES)},
        # Who made each attempt: its hand is compared by size, where two cameras
        # measured it, with the hand that did what is scored. The reported attempt
        # represents what is scored, even if the clinician's timed part runs into
        # another person's attempt.
        attempts=[{"start": t.start, "end": t.end, "status": t.status, "progress": t.progress,
                   "by": made_by(skeleton, _working_hand(scored if n == chosen else attempt), working)}
                  for n, ((t, *_), attempt) in enumerate(zip(trials, attempts))],
    )
