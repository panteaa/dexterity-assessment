"""Functional Dexterity Test: find the pegboard, read which pegs were turned and when, and score the test.

The apparatus is a block with a square grid of thick pegs. The two end faces of each
peg differ in color. The patient lifts each peg, turns it over in the fingers and puts
it back. The score is the time from when the hand sets off for the first peg until the
last peg is back in its hole, turned.

Which pegs were turned is read from the board, never from the hand:

* ``locate`` finds the pegs as bumps on a block in the depth data and fits a square
  grid through them. It then looks for the round tops in each camera's color image.
  The reading has to be aimed to within a few millimeters, and the two cameras agree
  on positions only to about five.
* ``analyze`` reads every peg thirty times a second from each camera, at two places
  that the peg's shape predicts: the middle of its top and the side that faces the
  camera. The depth sensor shows whether a peg is there with nothing in front of it,
  and the color of the top shows which face is up. Each reading is one face, the
  other face, no peg, or "cannot tell". Events are the changes between those states,
  each with the time span the readings allow. The board's position is checked twice a
  second, and a board that is pushed is followed to its new position.

The only thing assumed about the board is "thick pegs on a square grid". Its position
and size, the spacing, height and width of the pegs, and the two face colors are
measured in each recording. "Face A" is the face most pegs show at the start.

The tracked hand supplies what the board cannot. A return is timed when the peg is
first seen back in its hole. A lift is hidden under the fingers that grip the peg, so
the hand places it inside the span the board allows. The start is not visible on the
board either, and the spoken start signal is not recorded. The test is therefore timed
from when the hand left the place where it last rested away from the board
(``reach_onset``), which is why the score is an estimate. An event is confirmed only
when both cameras saw the state that followed it. A hand at the peg confirms nothing,
because a hand in the wrong place is the usual cause of a misread.

A recording may hold more than one pass over the board: a demonstration, a practice
run, then the timed test, which turns the pegs back to the face they began with. Each
pass is listed as an attempt, and one of them is reported as the trial. The items of
the score are the trial's turns, limited to those between the start and the end if the
clinician set them. Every other event is listed with ``evidence["counted"]`` False,
and ``evidence["why_not_counted"]`` gives the reason.

Anything done by a hand that plainly belongs to another person (``made_by``) while the
patient's hand was tracked away from it, such as an examiner demonstrating, is not part
of the patient's test and does not count. If the hand taken as the patient's is the
larger of the two, the clinician is asked who did the test
(``tasks.who_did_the_test``).

The penalties the clinician enters produce the total, and from it the rate in pegs per
second that is used to read children's results. If the hand's movements suggest a
penalty (the palm turned up, another hand at the board), or a peg came back unturned,
the event is flagged for the clinician to check. No suggestion changes a number.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from itertools import islice

import cv2
import numpy as np

from ue_assess.model import CONFIRMED, ESTIMATED, INFERRED, MEASURED, SINGLE, STATUS_ORDER, UNAVAILABLE, UNRELIABLE, Event, TaskResult, Trial, Value, site_number, worst
from ue_assess.pose.fuse import SIZE_SAMPLES, TWO_VIEWS, Hand3D, Skeleton3D
from ue_assess.pose.hand_models import FINGERTIPS, PALM
from ue_assess.tasks import (AFTER_END, ANOTHER_PERSON, ASK_WHO, BEFORE_START, BY_ANOTHER_PERSON, OTHER_ATTEMPT, bears_on, check, made_by,
                             who_did_the_test)
from ue_assess.tasks.scene import Region, TableScene

TASK = "FDT"

# -- The test's rules ----------------------------------------------------------------

# Pegs on the standard board, and the seconds its instructions for adults add for
# each penalty: turning the palm up, touching the board to help, dropping a peg
# (Aaron and Jansen, J Hand Ther 2003). For children, Gogola et al. (J Hand Surg Am
# 2013) recommend reporting pegs per second without penalties; that speed is reported
# too, and the penalties are the clinician's to enter or leave out.
PROTOCOL_PEGS = 16
PENALTY_S = {"supination": 5.0, "board_touch": 5.0, "drop": 10.0}
# When the test is stopped, unless the clinic's rules set their own limit: the
# default of the clinic's setting (``Settings.fdt_time_limit_s``).
TIME_LIMIT_S = 120.0

# -- Finding the board in the depth data ------------------------------------------

# Number of instants, spread over the recording, at which the table is mapped. Each
# costs two depth images. With two dozen, a peg that is out of its hole or under an
# arm most of the time is still seen in place in a fifth of them.
LOOKS = 24
# Cell size of the height map. One depth pixel covers about 1.6 mm of table at the
# working distance of 0.7 m, so finer cells would mostly be empty.
MAP_CELL_M = 0.002
# A surface belongs to the fixed scene if this share of the looks found it at the
# same height. A fifth lets a peg that is hidden or in the hand for most of the
# recording still be found.
STEADY_SHARE = 0.2
# "The same height" means within this band: twice the depth noise at 0.7 m, which is
# about 2 mm RMS (Intel's model, see geometry.plane.depth_noise_m).
STEADY_BAND_M = 0.004
# Width of the neighborhood a peg is compared with. It has to be wider than a peg
# (22 mm on the demo board) so that the surface around a peg is the board, and
# narrower than two pegs with their gap so that neighbors do not hide each other.
PEG_SPAN_M = 0.034
# Smoothing of the height map before peaks are taken, so that one peg does not
# produce several peaks. A fraction of a peg's radius.
PEG_BLUR_M = 0.003
# Two peg tops cannot be closer than one peg's width; peaks nearer than this to a
# higher peak are part of the same peg.
MIN_PEG_GAP_M = 0.020
# A peg has to rise at least this far above the surface around it. On the demo board
# the pegs stick out 13 mm and show in the height map as bumps of 6 to 14 mm; 4 mm
# is twice the depth noise.
MIN_RISE_M = 0.004
# The pegs are in a block, not on the bare table. Any block that holds a peg
# upright is thicker than this.
MIN_BLOCK_M = 0.010
# Plausible spacing of the holes: 44 to 47 mm on the demo board (each camera's depth
# data alone gives one end of that range), with a wide margin for other makes.
PITCH_RANGE_M = (0.030, 0.065)
# How far a bump may lie from its place on the grid. Bump centers scattered by up to
# 7 mm around the fitted grid on the demo board, where the two cameras' depth maps
# lie a few millimeters apart; this is still a third of the smallest spacing accepted.
GRID_SLACK_M = 0.010
# The pegs of one board have their tops at one height and sit on one surface. Tops on
# the demo board spread over 7 mm in the depth data, 4 mm either side of their median.
LEVEL_SLACK_M = 0.006
# A square grid has four unknowns; fewer bumps than this cannot show one.
MIN_PEGS = 4
# Up to this many pegs on one grid do not identify the test on the table. In the
# other two tests' demo recordings, pegs, blocks and clutter lined up four to six at
# a time. A Nine-Hole Peg Test board with all its pegs in can show nine, which still
# scores well below certain.
FEW_PEGS = 8
# Number of pegs on one grid at which the board is taken as certain: the sixteen of
# the standard board less the four a hand may hide (``HIDDEN_SHARE``).
SURE_PEGS = 12
# FDT pegs are thick: 22 mm wide at 46 mm spacing on the demo board (0.47). Pegs of
# the Nine-Hole Peg Test are a fifth to a third as wide as their spacing. The score
# falls from full to nothing between these two ratios of width to spacing.
THICK_PEG, THIN_PEG = 0.40, 0.25

# -- Finding the peg tops in the color images ------------------------------------

# Cell size of the flattened color views. A color pixel covers about 1.2 mm.
VIEW_CELL_M = 0.001
# Number of looks whose color images are used: those with the least above the
# board. Three, so that a peg hidden or out of its hole in one of them still shows
# in the others.
REFERENCE_LOOKS = 3
# Something this far above the steady surface is a hand or an arm: ten times the depth
# noise, and about the thickness of a finger lying on the pegs.
HAND_CLEARANCE_M = 0.020
# A peg top is recognized as a disc that differs in color from a ring around it.
# Radii as fractions of the hole spacing: the disc stays inside a thick peg's top
# (radius 0.23 of the spacing on the demo board) and the ring lies outside it while
# staying clear of the neighboring pegs.
TOP_CORE, TOP_RING = 0.15, (0.30, 0.40)
# Heights tried for the peg tops, relative to the height of the bumps in the depth
# map. The sensor rounds off objects this small: on the demo board the bumps peak
# 4 mm below the tops. It cannot read high by more than its noise.
TOP_SEARCH_M = (-0.002, 0.016)
# How far from the grid found in the depth data the tops are searched for in one
# camera's image: first all together, then each top separately, starting from that
# result. On the demo board the tops as a whole lay 4 mm from the depth grid, and
# single tops up to 5 mm from their place on it. The cameras' relative pose is good
# to about 5 mm.
VIEW_SLACK_M = 0.008
# Share of the pegs that may be hidden or out of their holes at any one moment
# while the board is still followed: a hand covers a few and holds one. On a board
# of sixteen that is four, a whole row, which is why color alone cannot distinguish
# the board from the same board shifted by one row.
HIDDEN_SHARE = 0.25

# -- Reading the pegs -------------------------------------------------------------

# Time between readings. Thirty a second resolves an event to 33 ms, well inside the
# span during which the fingers hide a peg anyway.
READ_STEP_S = 1.0 / 30.0
# Radius of the patch read on a peg top, as a fraction of the top's radius. Half
# leaves room for the board being a few millimeters off without touching the rim.
PROBE_SHARE = 0.5
# Spacing of the points inside the patch: about one color pixel.
PROBE_SPACING_M = 0.0011
# The patch read on the side of a peg: the part of the cylinder within this angle of
# facing the camera, where the surface is seen at more than 80% of its width, ...
SIDE_ARC_DEG = 35.0
# ... and between these shares of the peg's height above the board, clear of the rim
# of the top above and of the mouth of the hole below.
SIDE_BAND = (0.3, 0.7)
# A camera that looks down at a peg more steeply than this cannot read its side. The
# band read there is 5 mm tall on the demo board (whose pegs stick out 13 mm). At
# that angle it spans less than 1.8 mm across the camera's line of sight, about one
# depth pixel at the working distance (see MAP_CELL_M), and the reading lands on the
# rim of the top. The demo cameras looked down at the pegs at 30 to 44 degrees.
SIDE_STEEPEST_DEG = 70.0
# Fewest clean looks from which a face's shade or usual height at one peg is learned.
# With fewer, a single odd look could set it.
MIN_LOOKS = 5
# Two faces are distinguished only if their colors differ by this many times the
# scatter of clean looks at one face. On the demo recording the two faces were 13
# times that scatter apart for one camera and 8 times for the other. The looks at
# either face alone, split in two the same way, gave 2 to 3.
FACE_GAP = 6.0
# A look counts as a face when its color is within this share of the distance
# between the two faces. On the demo recording, tops with nothing in front of them
# stayed within 0.06 in nine looks out of ten and within 0.12 in all but one of ten
# thousand from one of the demo's cameras; the farthest were light tops in the shadow
# of the hand, which tints as well as darkens. None came nearer than 0.28 to the
# other face.
FACE_MATCH = 0.12
# A patch that straddles an edge is uneven. Tops with nothing in front of them were
# uneven by 0.01 to 0.04 of the distance between the faces, a few from the side
# camera by up to 0.08. A patch with a tenth of it covered by something as different
# as the other face reads 0.3.
FACE_EVEN = 0.10
# A hand over the board casts a shadow on the tops next to it. A face in shadow has
# nearly the same color, only darker, so a look is brightened before it is compared,
# by a factor of at most 1 / this value. On the demo recording the shadow took a
# light top down to 0.52 of its brightness. Below half, a light face could pass for a
# gray one.
DEEPEST_SHADOW = 0.5
# The depth sensor has to agree that a peg is there: its reading on the side must
# be within this much of what it usually is for that peg and face, and its reading on
# the top no more than this above the highest it usually is (for the face read lower,
# no nearer than this to where the other face reads; see ``name_looks``). On the demo
# recording the side of an untouched peg read within 3 mm of its median and the top, a
# smaller and noisier target, within 5 mm in 96 looks out of 100. A peg resting
# crooked on its hole read 4 to 11 mm high, a peg held half way in 6 to 15 mm high,
# and an empty hole 6 to 14 mm low.
LEVEL_M = 0.005
# A state has to be read for this long without contradiction to count. It guards
# against a single odd frame, not against a quick patient: a peg cannot be seated,
# seen and gone again within a tenth of a second.
HOLD_S = 0.1
# How often the board's position is checked. A push is over in a few tenths of a
# second, and the readings either side of one are dropped anyway.
TRACK_STEP_S = 0.5
# The shift and turn within which a pushed board is searched for around its last
# position. The shift has to stay well below the spacing of the pegs (46 mm on the
# demo board), where rows of tops repeat. Ten degrees of turn move the corner pegs
# of a board of sixteen by 17 mm. A board that moved further is searched for again
# in the depth data (see ``board_course``).
MOVE_REACH_M, MOVE_TURN_DEG = 0.030, 10.0
# How far from a spot the depth sensors may show a peg for it to count as being at
# that spot: twice the cell of the height map. The bump a peg makes in the map is
# about as wide as the peg and lies within 7 mm of its top, so a top's own spot is
# always on it. The allowance covers the last millimeters.
PEG_AIM_M = 0.004
# Pegs seen one spacing outside the grid, where the board has no hole, show that the
# board is somewhere else. One could be a fingertip on the edge of the block; two
# are a row of the board's own pegs.
STRAY_PEGS = 2
# A board found less than this far from where it was has not moved. On the demo
# recording, where it did not move, its position was found within 2.2 mm and 1
# degree at every check, with or without a hand over it. A top is 22 mm wide and is
# read in its middle half, so the reading tolerates a board that is 5 mm off.
MOVE_NOTICED_M, MOVE_NOTICED_DEG = 0.005, 2.0
# The clinician is told that the two cameras read a peg differently, or that the
# board was not found, once it adds up to this much time: twice the resolution of a
# hand-held stopwatch (``STOPWATCH_S``).
WORTH_TELLING_S = 1.0

# -- The hand -----------------------------------------------------------------------

# A hand is "at" a peg when one of its joints comes this close to the peg top: a
# peg's length (40 mm) plus the tracking error of a fingertip.
HAND_REACH_M = 0.06
# Thickness of a fingertip, generously: about 15 mm for an adult. A fingertip
# gripping a peg lies within the peg's radius plus this of the peg's axis; fingers on
# the neighboring peg are further away than that. (On the demo recording the
# fingertips down at a peg as it was lifted lay 15 mm from its axis in the median,
# 4 mm outside its radius.) It is not scaled to the patient's hand. A child's thinner
# finger grips nearer the axis and stays farther from the neighboring peg, so the
# adult value is valid for every smaller hand. The tracking error, which it also has
# to cover, does not shrink with the hand.
FINGER_M = 0.015
# Fingertips holding a seated peg stay at one height until the lift begins. On the
# demo recording their height scattered by 2 to 4 mm while they held; with 5 mm the
# lift was placed within 0.03 s of the span seen in the video for 14 of 16 pegs and
# 0.11 and 0.15 s late for the other two, where the tracking leaves a fingertip low
# after the peg has gone.
GRIP_SLACK_M = 0.005
# Scatter of the palm position of a hand that is not moving. In the stillest half
# seconds of the demo recordings it was 2 to 3 mm with both cameras on the hand;
# with one camera the distance along its line of sight comes from the depth sensor
# and is good to about a centimeter.
HAND_NOISE_M = 0.01
# A hand is resting while the middle of its palm stays within this distance of one
# place: twice the tracking noise, so that noise alone never ends a rest. The value
# errs toward treating a slow hand as moving: a slow reach mistaken for a rest would
# be cut out of the test's time.
REST_M = 0.02
# Two hands' palms cannot be nearer to each other than this many spans of the smaller
# hand (the largest distance between two of its palm joints) without overlapping: the
# knuckle row alone measures 0.78 of the span (pose/fuse.py). The tracker treats two
# hands found at one instant as separate from 0.75 spans apart (ONE_HAND_SPANS),
# which can leave one hand in twice: the fingers holding a peg can be detected as a
# separate hand, with its palm just beyond that distance from the real one. For the
# adult of the demo recordings this limit is 6 cm. A 4-year-old's palms side by side
# are 4 to 5 cm apart, 0.9 to 1.2 of the span.
OTHER_HAND_SPANS = 0.8
# The palm is called turned upward when its normal points more than 30 degrees above
# level. The protocol's wording is "turn your hand up to face the ceiling". On the
# demo recording, turned without supination, it stayed below -0.19 (11 degrees
# below level) while a peg was out, and below -0.7 for 15 of the 16 pegs.
PALM_UP = 0.5
# A hand-held stopwatch is good to about half a second. If the end of the test is
# known less precisely than that, the score says so. A hand also has to stay in one
# place for this long to count as resting there.
STOPWATCH_S = 0.5

UNKNOWN, FACE_A, FACE_B, ABSENT = 0, 1, 2, 3
STATE_NAMES = {UNKNOWN: "cannot tell", FACE_A: "face A up", FACE_B: "face B up", ABSENT: "peg absent"}

# Why an event of the reported attempt is not an item of the score
# (``evidence["why_not_counted"]``). A lift gets the same reason as its peg's return.
# If only the return came after the end the clinician set, the lift gets that reason.
BACK_AFTER_END = "the peg came back after the end of the timed part"
REPLACED = "the peg came back with the same face up"
TURNED_AGAIN = "the peg was turned again later, and only its last turn counts"
NOT_LEFT_TURNED = "the peg was not left with the turned face up"
TURNED_ALREADY = "the peg showed the turned face already when the attempt began"
NOT_BACK = "the peg was not seen back in its hole"

_UNSEEN = 1.0e3  # placeholder for cells without a height where a number is needed


# ---------------------------------------------------------------------------------
# Finding the board
# ---------------------------------------------------------------------------------


def steady_height(maps: np.ndarray) -> np.ndarray:
    """Height of the fixed scene in every cell, from height maps taken at several instants.

    ``maps`` is (instants, rows, columns) with NaN where a cell was not seen. A hand or
    arm passes over a cell at changing heights, while the table, the board and a peg
    standing in its hole are found at the same height again and again. The answer for
    a cell is the lowest height at which ``STEADY_SHARE`` of the instants (two at
    least) agree to within ``STEADY_BAND_M``: the middle of the band those readings
    span. NaN if there is none. "Lowest" matters when an arm rests in one place for
    much of a recording: it is steady too, but it can only be above the apparatus,
    never beneath it.
    """
    ordered = np.sort(maps, axis=0)  # NaN sorts to the end
    agree = max(2, int(np.ceil(STEADY_SHARE * len(maps))))
    if agree > len(maps):
        return np.full(maps.shape[1:], np.nan, dtype=np.float32)
    with np.errstate(invalid="ignore"):
        tight = (ordered[agree - 1:] - ordered[:len(maps) - agree + 1]) <= STEADY_BAND_M
    first = np.argmax(tight, axis=0)
    rows, cols = np.indices(first.shape)
    level = 0.5 * (ordered[first, rows, cols] + ordered[first + agree - 1, rows, cols])
    return np.where(tight.any(axis=0), level, np.nan).astype(np.float32)


def _disc(diameter_cells: float) -> np.ndarray:
    size = max(1, int(round(diameter_cells))) | 1  # odd, so that it has a center cell
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _rise(height: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far each cell of a height map stands above the surface around it.

    Returns which cells were seen, the surface around each cell (what is left when
    everything narrower than ``PEG_SPAN_M`` is removed from the map) and the rise
    above it, smoothed over ``PEG_BLUR_M``.
    """
    seen = np.isfinite(height)
    # Unseen cells are given a huge height so that they never pass for low ground.
    filled = np.where(seen, height, _UNSEEN).astype(np.float32)
    around = cv2.morphologyEx(filled, cv2.MORPH_OPEN, _disc(PEG_SPAN_M / cell_m))
    rise = np.where(seen & (around < _UNSEEN / 2), filled - around, 0.0).astype(np.float32)
    return seen, around, cv2.GaussianBlur(rise, (0, 0), PEG_BLUR_M / cell_m)


def find_pegs(height: np.ndarray, cell_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Places where something narrow stands up from a raised flat surface.

    Returns the peaks as fractional (column, row) cells, the height of each peak and
    the height of the surface around it.
    """
    seen, around, rise = _rise(height, cell_m)
    highest_nearby = cv2.dilate(rise, _disc(MIN_PEG_GAP_M / cell_m))
    rows, cols = np.nonzero((rise == highest_nearby) & (rise >= MIN_RISE_M) & (around >= MIN_BLOCK_M) & seen)
    return np.stack([cols, rows], axis=1).astype(float), around[rows, cols] + rise[rows, cols], around[rows, cols]


def peg_evidence(height: np.ndarray, cell_m: float, top_m: float, block_m: float) -> np.ndarray:
    """How strongly a height map indicates a peg of the board at each cell.

    The value runs from +1, a peg (something narrow that rises twice ``MIN_RISE_M``
    or more from a surface as high as the block, to no higher than a peg top),
    to -1, flat ground (the bare block, an empty hole or the table). It is 0 where
    the map gives no evidence: a cell that was not seen, a cell under something
    higher than a peg top, such as a hand, or a narrow thing on anything other
    than the block.
    """
    seen, around, rise = _rise(height, cell_m)
    says = np.clip(rise / MIN_RISE_M - 1.0, -1.0, 1.0)
    with np.errstate(invalid="ignore"):
        says[(says > 0.0) & ~(np.abs(around - block_m) <= LEVEL_SLACK_M)] = 0.0
        says[~seen | (height > top_m + LEVEL_SLACK_M)] = 0.0
    return says


def pegs_seen(evidence: np.ndarray, cells: np.ndarray, reach: int) -> tuple[int, int]:
    """How many of the given spots show a peg, and how many flat ground.

    ``evidence`` is a map of ``peg_evidence`` and ``cells`` the spots as (column, row).
    Each spot is judged by the strongest evidence for a peg within ``reach`` cells of
    it; half way to either end of the scale counts as clear. Spots outside the map
    show neither.
    """
    strongest = cv2.dilate(evidence, _disc(2 * reach + 1))
    x, y = np.round(cells).astype(int).T
    inside = (x >= 0) & (x < evidence.shape[1]) & (y >= 0) & (y < evidence.shape[0])
    values = strongest[y[inside], x[inside]]
    return int((values >= 0.5).sum()), int((values <= -0.5).sum())


@dataclass(frozen=True)
class Grid:
    """A square grid of peg places on the table.

    Node (column a, row b) lies at ``origin + a * u + b * v`` with ``v`` being ``u``
    turned a quarter turn. ``standing`` marks the nodes at which a peg was seen.
    """

    origin: np.ndarray
    u: np.ndarray
    standing: np.ndarray  # (rows, columns) bool
    top_m: float  # height of the peg tops as the depth sensor reports them
    block_m: float  # height of the surface the pegs stand in

    @property
    def v(self) -> np.ndarray:
        return np.array([-self.u[1], self.u[0]])

    @property
    def pitch(self) -> float:
        return float(np.linalg.norm(self.u))

    def nodes(self) -> np.ndarray:
        """World (x, y) of every node, row by row: (rows * columns, 2)."""
        rows, cols = self.standing.shape
        a, b = np.meshgrid(np.arange(cols), np.arange(rows))
        return self.origin + a.reshape(-1, 1) * self.u + b.reshape(-1, 1) * self.v


def _grid_steps(offsets: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Offsets from a node expressed in grid steps along u and along its quarter turn."""
    v = np.array([-u[1], u[0]])
    return np.stack([offsets @ u, offsets @ v], axis=1) / (u @ u)


def solve_grid(points: np.ndarray, steps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares origin and step of a square grid from points at known whole steps.

    A point at (a, b) steps lies at ``origin + a * u + b * v`` with ``v = (-u_y, u_x)``,
    which is linear in the four unknowns.
    """
    a, b = steps[:, 0].astype(float), steps[:, 1].astype(float)
    one, zero = np.ones_like(a), np.zeros_like(a)
    design = np.concatenate([np.stack([one, zero, a, -b], axis=1), np.stack([zero, one, b, a], axis=1)])
    solution = np.linalg.lstsq(design, np.concatenate([points[:, 0], points[:, 1]]), rcond=None)[0]
    return solution[:2], solution[2:]


def _largest_block(nodes: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """The biggest group of grid nodes joined edge to edge."""
    best: set[tuple[int, int]] = set()
    left = set(nodes)
    while left:
        group, frontier = set(), [left.pop()]
        while frontier:
            a, b = frontier.pop()
            group.add((a, b))
            for near in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                if near in left:
                    left.remove(near)
                    frontier.append(near)
        if len(group) > len(best):
            best = group
    return best


def fit_grid(points: np.ndarray, top: np.ndarray, base: np.ndarray) -> Grid | None:
    """The square grid that the most pegs stand on, or None if there is no such grid.

    ``points`` are candidate peg positions (n, 2) in meters, ``top`` and ``base`` the
    height of each and of the surface around it. Every pair of candidates a plausible
    spacing apart is tried as two neighboring holes; the pair whose grid collects the
    most candidates of the same top and base height wins and is refined by least
    squares. Candidates that fall on the grid but are not joined to the main group
    edge to edge are clutter that happens to line up, and are left out.
    """
    if len(points) < MIN_PEGS:
        return None
    apart = np.linalg.norm(points[:, None] - points[None], axis=2)
    alike = (np.abs(top[:, None] - top[None]) <= LEVEL_SLACK_M) & (np.abs(base[:, None] - base[None]) <= LEVEL_SLACK_M)
    neighbors = np.triu(alike & (apart >= PITCH_RANGE_M[0]) & (apart <= PITCH_RANGE_M[1]), 1)

    def on_grid(origin: np.ndarray, u: np.ndarray, like: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        steps = _grid_steps(points - origin, u)
        whole = np.round(steps)
        return like & (np.linalg.norm(steps - whole, axis=1) * np.linalg.norm(u) <= GRID_SLACK_M), whole.astype(int)

    best_count, best = 0, None
    for i, j in zip(*np.nonzero(neighbors)):
        fits, whole = on_grid(points[i], points[j] - points[i], alike[i])
        count = len({tuple(w) for w in whole[fits]})
        if count > best_count:
            best_count, best = count, (i, j)
    if best is None or best_count < MIN_PEGS:
        return None

    i, j = best
    origin, u, like = points[i], points[j] - points[i], alike[i]
    for _ in range(2):
        fits, whole = on_grid(origin, u, like)
        origin, u = solve_grid(points[fits], whole[fits])
        like = (np.abs(top - np.median(top[fits])) <= LEVEL_SLACK_M) & (np.abs(base - np.median(base[fits])) <= LEVEL_SLACK_M)

    # The same grid can be described from four directions. Take the one whose rows
    # run most nearly along world x, so that site numbers do not depend on which two
    # pegs happened to seed the fit.
    u = max((u, np.array([-u[1], u[0]]), -u, np.array([u[1], -u[0]])), key=lambda d: d[0])
    fits, whole = on_grid(origin, u, like)
    block = _largest_block({tuple(w) for w in whole[fits]})
    if len(block) < MIN_PEGS:
        return None
    a0, b0 = min(a for a, _ in block), min(b for _, b in block)
    standing = np.zeros((max(b for _, b in block) - b0 + 1, max(a for a, _ in block) - a0 + 1), dtype=bool)
    for a, b in block:
        standing[b - b0, a - a0] = True
    in_block = fits & np.array([tuple(w) in block for w in whole])
    v = np.array([-u[1], u[0]])
    return Grid(origin + a0 * u + b0 * v, u, standing, float(np.median(top[in_block])), float(np.median(base[in_block])))


def grid_in(maps: np.ndarray, region: Region) -> tuple[Grid, np.ndarray, np.ndarray] | None:
    """The board's grid in height maps of ``region`` taken at several instants.

    Returns the grid, the map of the fixed scene it was found in, and which of the
    instants went into that map; None if there is no grid.

    The board may be pushed during a recording, and combining the heights of all
    instants would then blur its positions into no board at all. So the grid is
    first searched for in each map separately. The map with the most pegs on one
    grid (the earliest, if several tie) sets the board's position. The fixed scene
    is then computed from that map and the maps that show their pegs at the same
    places, and the grid is the one found in that scene. A single map is not
    trusted alone, because a hand held still looks like pegs for a moment.
    """
    def grid_of(height: np.ndarray) -> Grid | None:
        cells, top, base = find_pegs(height, MAP_CELL_M)
        return fit_grid(region.point_of(cells, MAP_CELL_M), top, base)

    alone = [grid_of(height) for height in maps]
    found = [k for k, grid in enumerate(alone) if grid is not None]
    if not found:
        return None
    places = alone[max(found, key=lambda k: alone[k].standing.sum())].nodes()
    same = np.zeros(len(maps), dtype=bool)
    for k in found:
        standing = alone[k].nodes()[alone[k].standing.ravel()]
        same[k] = (np.linalg.norm(standing[:, None] - places[None], axis=2).min(axis=1) <= GRID_SLACK_M).all()
    steady = steady_height(maps[same])
    grid = grid_of(steady)
    return None if grid is None else (grid, steady, same)


def place_between(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """The push that takes the peg places ``before`` to ``after``: (dx, dy, turn).

    Both are (rows, columns, 2) in meters. The turn is in radians, about the middle
    of the places, as in ``pushed``. A square grid looks the same after a quarter
    turn, so the rows of ``after`` may be the columns of ``before``. Each way of
    matching the two is tried, and the one with the smallest turn is returned.
    """
    quarter_turns = range(4) if before.shape[0] == before.shape[1] else (0, 2)
    best = None
    for k in quarter_turns:
        matched = np.rot90(after, k).reshape(-1, 2)
        was, now = before.reshape(-1, 2) - before.reshape(-1, 2).mean(axis=0), matched - matched.mean(axis=0)
        turn = np.arctan2((was[:, 0] * now[:, 1] - was[:, 1] * now[:, 0]).sum(), (was * now).sum())
        if best is None or abs(turn) < abs(best[2]):
            best = np.array([*(matched.mean(axis=0) - before.reshape(-1, 2).mean(axis=0)), turn])
    return best


def outside_places(places: np.ndarray) -> np.ndarray:
    """The spots one spacing outside a grid of peg places: where the next peg would
    be along every row and column and past every corner, if the board continued.

    ``places`` is (rows, columns, 2); returns (spots, 2).
    """
    rows, columns = places.shape[:2]
    # A grid with a single row or column has no measured step in the other
    # direction. The holes are spaced the same both ways, so the known step is
    # turned a quarter turn.
    along = np.diff(places, axis=1).mean(axis=(0, 1)) if columns > 1 else None
    across = np.diff(places, axis=0).mean(axis=(0, 1)) if rows > 1 else np.array([-along[1], along[0]])
    if along is None:
        along = np.array([across[1], -across[0]])
    return np.array([places[0, 0] + a * along + b * across for a in range(-1, columns + 1) for b in range(-1, rows + 1)
                     if a in (-1, columns) or b in (-1, rows)])


def _ring(inner_cells: float, outer_cells: float) -> np.ndarray:
    """Averaging kernel over the ring between two radii (a disc when the inner is 0)."""
    reach = int(np.ceil(outer_cells))
    y, x = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    kernel = ((np.hypot(x, y) >= inner_cells) & (np.hypot(x, y) <= outer_cells)).astype(np.float32)
    return kernel / kernel.sum()


def top_contrast(view: np.ndarray, cell_m: float, pitch_m: float) -> np.ndarray:
    """How much each spot of a flattened view looks like the middle of a round peg top.

    The value is the color distance between a disc around the spot and a ring around
    that disc. It is the same whichever of the two is darker, so it works for either
    face of a peg.
    """
    image = view.astype(np.float32)
    inside = cv2.filter2D(image, -1, _ring(0.0, TOP_CORE * pitch_m / cell_m), borderType=cv2.BORDER_REPLICATE)
    around = cv2.filter2D(image, -1, _ring(TOP_RING[0] * pitch_m / cell_m, TOP_RING[1] * pitch_m / cell_m),
                          borderType=cv2.BORDER_REPLICATE)
    return np.linalg.norm(inside - around, axis=2)


def _peak(values: np.ndarray) -> tuple[int, int]:
    """Row and column of the highest value, or the middle of the cells that share it.

    An evenly colored peg top gives the same contrast over a few cells, and the
    first of those cells would be off to one side.
    """
    rows, cols = np.nonzero(values >= values.max() - 1e-3 * abs(values.max()))
    return int(round(rows.mean())), int(round(cols.mean()))


def best_shift(contrasts: list[np.ndarray], cells: list[np.ndarray], reach: int) -> tuple[np.ndarray, float]:
    """The common shift, in whole cells, that puts the grid nodes on the most contrast.

    ``contrasts`` holds one map per camera and ``cells`` the nodes' (column, row) in
    each. The ``HIDDEN_SHARE`` of the nodes with the least contrast in a camera is left
    out of its sum, so that a peg under a hand or out of its hole does not affect the
    answer. Returns the shift as (columns, rows) and the mean contrast it reaches.
    """
    total = np.zeros((2 * reach + 1, 2 * reach + 1))
    for contrast, centers in zip(contrasts, cells):
        padded = np.pad(contrast, reach)
        windows = [padded[y:y + 2 * reach + 1, x:x + 2 * reach + 1] for x, y in np.round(centers).astype(int)
                   if 0 <= x < contrast.shape[1] and 0 <= y < contrast.shape[0]]
        if windows:
            total += np.sort(np.stack(windows), axis=0)[int(HIDDEN_SHARE * len(windows)):].mean(axis=0)
    row, col = _peak(total)
    return np.array([col - reach, row - reach], dtype=float), float(total[row, col]) / len(contrasts)


def grid_in_view(contrast: np.ndarray, cells: np.ndarray, steps: np.ndarray, reach: int) -> np.ndarray:
    """The grid through the peg tops that one camera's contrast map shows.

    ``cells`` are the expected (column, row) of the nodes and ``steps`` their whole
    grid steps. Near each node the spot of highest contrast is taken as that peg's
    top, and a grid is fitted through the tops that show clearly (at least half the
    typical contrast). Returns the fitted grid's nodes as cells, or the expected
    cells unchanged when too few tops show.
    """
    padded = np.pad(contrast, reach)
    peaks, values = np.zeros((len(cells), 2)), np.zeros(len(cells))
    for n, (x, y) in enumerate(np.round(cells).astype(int)):
        window = padded[y:y + 2 * reach + 1, x:x + 2 * reach + 1]
        row, col = _peak(window)
        peaks[n], values[n] = (x + col - reach, y + row - reach), window[row, col]
    clear = values >= 0.5 * np.median(values)
    if clear.sum() < MIN_PEGS:
        return cells
    origin, u = solve_grid(peaks[clear], steps[clear])
    return origin + steps[:, :1] * u + steps[:, 1:] * np.array([-u[1], u[0]])


def top_radius(view: np.ndarray, cells: np.ndarray, cell_m: float, pitch_m: float) -> float | None:
    """Radius of the peg tops in a flattened view, in meters.

    Around each node the color is compared, circle by circle, with the color at the
    node itself. Inside the top the difference stays small; at the rim it jumps. The
    radius is where the typical peg has reached half of its jump. None when the view
    shows no such rim.
    """
    radii = np.arange(1.0, 0.5 * pitch_m / cell_m)
    angles = np.linspace(0.0, 2.0 * np.pi, 32, endpoint=False)
    x = cells[:, None, None, 0] + radii[None, :, None] * np.cos(angles)
    y = cells[:, None, None, 1] + radii[None, :, None] * np.sin(angles)
    image = view.astype(np.float32)
    on_circles = cv2.remap(image, x.reshape(len(cells), -1).astype(np.float32), y.reshape(len(cells), -1).astype(np.float32),
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).reshape(len(cells), len(radii), len(angles), 3)
    center = on_circles[:, :2].mean(axis=(1, 2))
    step = np.linalg.norm(on_circles.mean(axis=2) - center[:, None], axis=2)  # (nodes, radii)
    jump = step.max(axis=1, keepdims=True)
    profile = np.median(step / np.maximum(jump, 1e-6), axis=0)
    beyond = np.nonzero(profile >= 0.5)[0]
    if len(beyond) == 0 or beyond[0] == 0:
        return None
    k = beyond[0]
    # Linear interpolation between the two circles either side of the half-way point.
    return float((radii[k - 1] + (0.5 - profile[k - 1]) / (profile[k] - profile[k - 1])) * cell_m)


def _search_region(scene: TableScene, skeleton: Skeleton3D) -> Region:
    """Where to look for the board: around the hands and around the spot the cameras face."""
    palms = [hand.xyz[:, list(PALM), :2].reshape(-1, 2) for hand in skeleton.hands]
    by_hand = scene.working_region(np.concatenate(palms) if palms else None)
    by_view = scene.working_region(None)
    return Region(min(by_hand.x0, by_view.x0), min(by_hand.y0, by_view.y0), max(by_hand.x1, by_view.x1), max(by_hand.y1, by_view.y1))


def _view_region(points: np.ndarray, margin_m: float) -> Region:
    low, high = points.min(axis=0) - margin_m, points.max(axis=0) + margin_m
    return Region(float(low[0]), float(low[1]), float(high[0]), float(high[1]))


def _block_outline(steady: np.ndarray, region: Region, grid: Grid, near: np.ndarray) -> np.ndarray:
    """Corners of the block the pegs stand in.

    The block is the piece of the fixed scene, as high as the block's top or higher,
    that holds most of the cells marked in ``near`` (those within one spacing of a
    peg place). Its outline is the smallest rectangle around it. The pegs' own cells
    are among them, so such a piece always exists. Lower cells are left out. Along
    the edges that face away from a camera, the depth readings smear between the
    block and the table behind it, and taking everything above half the block's
    height makes the outline of the demo block 2 cm too wide.
    """
    solid = np.nan_to_num(steady, nan=0.0) >= grid.block_m - LEVEL_SLACK_M
    _, labels = cv2.connectedComponents(solid.astype(np.uint8))
    rows, cols = np.nonzero(labels == np.bincount(labels[near & solid]).argmax())
    corners = cv2.boxPoints(cv2.minAreaRect(np.stack([cols, rows], axis=1).astype(np.float32)))
    return region.point_of(corners, MAP_CELL_M)


def _tops_in_color(scene: TableScene, grid: Grid, images: dict[str, list[np.ndarray]]) -> tuple[float, dict[str, np.ndarray], float | None, dict[str, float]]:
    """Where the round peg tops are in the color images ``images`` of each camera.

    Returns the height of the tops, each camera's (x, y) of every top at that height,
    the radius of a top (measured in each camera's first image), and how strongly the
    tops showed to each camera.
    """
    nodes, pitch = grid.nodes(), grid.pitch
    slack = int(round(VIEW_SLACK_M / VIEW_CELL_M))
    board = _view_region(nodes, pitch)
    node_cells = board.cell_of(nodes, VIEW_CELL_M)
    heights = grid.top_m + np.arange(TOP_SEARCH_M[0], TOP_SEARCH_M[1] + 1e-9, 0.001)
    serials = list(images)
    # For each height the tops might have, flatten each camera's images at that height
    # and see how well round tops line up with the grid, and with what sideways shift.
    contrasts = [[sum(top_contrast(scene.flatten(serial, image, board, float(z), VIEW_CELL_M), VIEW_CELL_M, pitch) for image in images[serial])
                  / len(images[serial]) for z in heights] for serial in serials]
    fits = [[best_shift([contrast], [node_cells], slack) for contrast in per_height] for per_height in contrasts]
    shifts = np.array([[shift for shift, _ in per_height] for per_height in fits])  # (cameras, heights, 2)
    found = np.array([[value for _, value in per_height] for per_height in fits])
    # A wrong height moves the tops sideways in an image, in a different direction for
    # each camera. Among the heights at which the tops show well, the true one is
    # where the cameras' shifts agree. With a single camera it is where the shift
    # from the depth grid is smallest.
    shown = (found / np.maximum(found.max(axis=1, keepdims=True), 1e-9)).mean(axis=0)
    apart = np.linalg.norm(shifts - (shifts.mean(axis=0) if len(serials) > 1 else 0.0), axis=2).max(axis=0)
    best = int(np.argmin(np.where(shown >= 0.9 * shown.max(), apart, np.inf)))
    top_m = float(heights[best])

    # Each camera's own grid through the tops it shows at that height. The cameras'
    # grids differ by the remaining calibration error between them.
    steps = np.stack(np.meshgrid(np.arange(grid.standing.shape[1]), np.arange(grid.standing.shape[0])), axis=-1).reshape(-1, 2)
    view_cells = {serial: grid_in_view(contrasts[s][best], node_cells + shifts[s, best], steps, slack) for s, serial in enumerate(serials)}
    radii = [top_radius(scene.flatten(serial, images[serial][0], board, top_m, VIEW_CELL_M), view_cells[serial], VIEW_CELL_M, pitch)
             for serial in serials]
    radii = [r for r in radii if r is not None]
    tops = {serial: board.point_of(cells, VIEW_CELL_M) for serial, cells in view_cells.items()}
    return top_m, tops, float(np.median(radii)) if radii else None, {serial: float(found[s, best]) for s, serial in enumerate(serials)}


def first_pictures(scene: TableScene, times: np.ndarray, count: int) -> dict[str, list[np.ndarray]]:
    """Up to ``count`` color pictures of each camera, taken at ``times`` in that order.

    A picture that cannot be decoded is skipped, and the picture at the next time is
    used instead. A camera with no picture that can be decoded is left out.
    """
    found = {}
    for serial in scene.serials:
        pictures = (scene.color(serial, float(t)) for t in times)
        found[serial] = list(islice((picture for picture in pictures if picture is not None), count))
    return {serial: pictures for serial, pictures in found.items() if pictures}


def locate(scene: TableScene, skeleton: Skeleton3D) -> dict | None:
    """Find the pegboard. Returns its description in world coordinates, or None."""
    region = _search_region(scene, skeleton)
    start, end = scene.recording.overlap
    times = np.linspace(start, end, LOOKS + 2)[1:-1]
    maps = np.stack([scene.height_map(float(t), region, MAP_CELL_M) for t in times])
    found = grid_in(maps, region)
    if found is None:
        return None
    grid, steady, same = found
    nodes, pitch = grid.nodes(), grid.pitch

    # Color images from the looks that show the board at this place, ordered by how
    # little was above the board, clearest first. Without any, the tops cannot be found.
    xs, ys = region.grid(MAP_CELL_M)
    near = (np.hypot(xs[None, :, None] - nodes[:, 0], ys[:, None, None] - nodes[:, 1]) <= pitch).any(axis=2)
    with np.errstate(invalid="ignore"):
        covered = np.array([(look[near] > steady[near] + HAND_CLEARANCE_M).sum() for look in maps[same]])
    images = first_pictures(scene, times[same][np.argsort(covered, kind="stable")], REFERENCE_LOOKS)
    if not images:
        return None
    top_m, tops, radius, contrast = _tops_in_color(scene, grid, images)

    standing = grid.standing.ravel()
    width_to_pitch = 2.0 * radius / pitch if radius else 0.0
    score = (np.clip((standing.sum() - FEW_PEGS) / (SURE_PEGS - FEW_PEGS), 0.0, 1.0)
             * np.clip((width_to_pitch - THIN_PEG) / (THICK_PEG - THIN_PEG), 0.0, 1.0))

    middle = np.mean(list(tops.values()), axis=0)
    sites = np.column_stack([middle, np.full(len(middle), top_m)])
    outline = _block_outline(steady, region, grid, near)
    outline = np.column_stack([outline, np.full(len(outline), grid.block_m)])
    as_list = lambda array: np.round(array, 4).tolist()  # noqa: E731
    return {
        "score": round(float(score), 2),
        "sites": as_list(sites),
        "rows": int(grid.standing.shape[0]),
        "columns": int(grid.standing.shape[1]),
        "pitch_m": round(pitch, 4),
        "peg_top_m": round(top_m, 4),
        "peg_top_radius_m": round(radius, 4) if radius else None,
        "block_top_m": round(grid.block_m, 4),
        # Whether a peg was seen standing at each site when the board was found.
        "standing": standing.tolist(),
        # Where each camera's image shows each top, relative to "sites". The offset is
        # the remaining calibration error between the cameras, a few millimeters at most.
        "view_offsets_m": {serial: as_list(xy - middle) for serial, xy in tops.items()},
        "top_contrast": {serial: round(value, 1) for serial, value in contrast.items()},
        "display": {"sites": as_list(sites), "outline": as_list(np.vstack([outline, outline[:1]]))},
    }


# ---------------------------------------------------------------------------------
# Reading the pegs
# ---------------------------------------------------------------------------------


@dataclass
class Looks:
    """What one camera saw at every peg place at every analyzed instant.

    Two patches are read per place, both on the surface of a peg standing in its
    hole: one in the middle of the top and one on the side that faces the camera. The
    color of the top shows which face is up. A height is that of the surface the
    depth sensor finds along the rays through a patch, in meters above the table.
    With a peg in place and nothing in front, that is the patch itself. With a hand
    in the way it is something higher. With the peg gone it is the board or the
    inside of the hole behind. NaN where there is no depth.
    """

    color: np.ndarray  # (instants, sites, 3) mean color of the patch on the top
    spread: np.ndarray  # (instants, sites) unevenness of the color inside that patch
    top: np.ndarray  # (instants, sites) height seen through the patch on the top
    side: np.ndarray  # (instants, sites) height seen through the patch on the side

    @classmethod
    def blank(cls, instants: int, sites: int) -> "Looks":
        """Looks in which nothing has been read."""
        shape = (instants, sites)
        return cls(np.full(shape + (3,), np.nan, np.float32), *(np.full(shape, np.nan, np.float32) for _ in range(3)))

    def fill(self, when: np.ndarray, part: "Looks") -> None:
        """Copy ``part`` into the instants marked in ``when``."""
        for f in fields(self):
            getattr(self, f.name)[when] = getattr(part, f.name)


def top_patch(tops: np.ndarray, radius_m: float) -> np.ndarray:
    """Points filling a disc of the given radius around each peg top: (sites, points, 3)."""
    steps = np.arange(-radius_m, radius_m + 1e-9, PROBE_SPACING_M)
    x, y = np.meshgrid(steps, steps)
    inside = np.hypot(x, y) <= radius_m
    offsets = np.stack([x[inside], y[inside], np.zeros(inside.sum())], axis=1)
    return tops[:, None, :] + offsets[None]


def side_patch(tops: np.ndarray, block_m: float, radius_m: float, camera: np.ndarray) -> np.ndarray:
    """Points on the part of each peg's side that faces a camera at ``camera`` (x, y, z): (sites, points, 3).

    A peg is a cylinder of the given radius that runs from the block's surface up to
    its top. The points lie on that cylinder, within ``SIDE_ARC_DEG`` of the direction
    toward the camera and within ``SIDE_BAND`` of the peg's height above the block. A
    camera that looks down at a peg more steeply than ``SIDE_STEEPEST_DEG``, or is
    directly above it, cannot see its side. That peg's points are NaN, which
    ``_seen_height`` treats as having no depth reading.
    """
    toward = camera[:2] - tops[:, :2]
    reach = np.linalg.norm(toward, axis=1)
    middle = block_m + np.mean(SIDE_BAND) * (tops[:, 2] - block_m)
    steep = (reach < 1e-6) | (np.degrees(np.arctan2(camera[2] - middle, reach)) > SIDE_STEEPEST_DEG)
    toward = toward / np.where(steep, 1.0, reach)[:, None]
    across = np.stack([-toward[:, 1], toward[:, 0]], axis=1)
    points = []
    for angle in np.radians(np.linspace(-SIDE_ARC_DEG, SIDE_ARC_DEG, 5)):
        xy = tops[:, :2] + radius_m * (np.cos(angle) * toward + np.sin(angle) * across)
        for share in np.linspace(SIDE_BAND[0], SIDE_BAND[1], 4):
            points.append(np.column_stack([xy, block_m + share * (tops[:, 2] - block_m)]))
    patch = np.stack(points, axis=1)
    patch[steep] = np.nan
    return patch


def _seen_height(scene: TableScene, serial: str, patches: np.ndarray, depth_raw: np.ndarray) -> np.ndarray:
    """Height of the surface a camera's depth sensor finds along the rays through each
    patch (patches, points, 3): the median over the patch, or NaN when fewer than half
    of its rays have a depth reading."""
    camera, pose = scene.cameras[serial], scene.rig.world_from_camera[serial]
    pixels = scene.to_pixels(serial, patches)
    # A depth reading z along a pixel's ray puts the surface at camera position
    # + z * (ray direction scaled to unit depth).
    climb = pose.rotate(camera.calibration.color.rays(pixels))[..., 2]
    height = pose.t[2] + climb * camera.calibration.depth_at_color_pixels(depth_raw, np.nan_to_num(pixels, nan=-100.0))
    out = np.full(len(patches), np.nan, dtype=np.float32)
    enough = np.isfinite(height).mean(axis=1) >= 0.5
    out[enough] = np.nanmedian(height[enough], axis=1)
    return out


def _look(scene: TableScene, serial: str, tops: np.ndarray, block_m: float, radius_m: float, times: np.ndarray) -> Looks:
    """Read one camera's color and depth at every peg place at the given times.

    A time whose picture cannot be decoded is left unread, as if the camera had
    taken no picture.
    """
    on_top = top_patch(tops, PROBE_SHARE * radius_m)
    on_side = side_patch(tops, block_m, radius_m, scene.rig.world_from_camera[serial].t)
    looks = Looks.blank(len(times), len(tops))
    for k, t in enumerate(times):
        picture = scene.color(serial, float(t))
        if picture is None:
            continue
        values = scene.sample(serial, picture, on_top)
        looks.color[k] = values.mean(axis=1)
        looks.spread[k] = np.linalg.norm(values.std(axis=1), axis=1)
        depth_raw = scene.depth(serial, float(t))
        looks.top[k], looks.side[k] = _seen_height(scene, serial, on_top, depth_raw), _seen_height(scene, serial, on_side, depth_raw)
    return looks


@dataclass
class Faces:
    """What the pegs look like to one camera."""

    color: np.ndarray  # (sites, faces, 3): each site's own color of each face
    match: float  # color distance within which a look counts as a face
    even: float  # largest unevenness of a patch that lies wholly on one surface
    top: np.ndarray  # (sites, faces) highest height the depth sensor keeps reporting for the top of a standing peg
    side: np.ndarray  # (sites, faces) height it reports on the side of a standing peg


def find_faces(color: np.ndarray) -> tuple[np.ndarray, float]:
    """The one or two colors that clean looks at peg tops keep returning to.

    ``color`` is (looks, 3). Returns the face colors, darker first, as (faces, 3) and
    the scatter of the looks around them. The looks are split in two along the
    direction in which they vary most. The halves are two faces only if the distance
    between their centers is at least ``FACE_GAP`` times the scatter within the more
    scattered half (taken as at least one level of an 8-bit color channel), so that
    a handful of looks at other things does not pass for a second face. Medians are
    used throughout because of such looks. A scatter is the median distance from the
    middle times 1.4826, which equals the standard deviation for normally
    distributed looks. A face's own color is taken from the brighter half of its
    looks, because looks in shadow are darker, never brighter.
    """
    center = np.median(color, axis=0)
    axis = np.linalg.svd(color - center, full_matrices=False)[2][0]
    axis = axis if axis.sum() >= 0 else -axis  # pointing from dark to bright
    along = (color - center) @ axis
    in_light = lambda part: np.median(color[part][along[part] >= np.median(along[part])], axis=0)  # noqa: E731
    # Two medians, each over the looks nearer to it than to the other. They settle
    # within a few passes; ten is more than enough.
    low, high = np.percentile(along, [5, 95])
    for _ in range(10):
        upper = np.abs(along - high) < np.abs(along - low)
        if upper.all() or not upper.any():
            break
        low, high = np.median(along[~upper]), np.median(along[upper])
    within = lambda part, middle: 1.4826 * float(np.median(np.abs(along[part] - middle)))  # noqa: E731
    # A scatter is taken as at least one level of an 8-bit color channel.
    if upper.all() or not upper.any() or high - low < FACE_GAP * max(within(~upper, low), within(upper, high), 1.0):
        return in_light(np.ones(len(color), dtype=bool))[None], 1.4826 * float(np.median(np.linalg.norm(color - center, axis=1)))
    return np.stack([in_light(~upper), in_light(upper)]), 1.4826 * float(np.median(np.abs(along - np.where(upper, high, low))))


def usual_height(heights: np.ndarray) -> float:
    """The height that readings of a standing peg keep returning to.

    The readings may include some of a hand held over the peg, which are higher and
    scattered. The lowest height that keeps recurring is found the same way as for
    the height map (``steady_height``). The peg's own readings scatter around it by
    about as much again as the band of that search, mostly upward. Their median is
    the answer.
    """
    lowest = float(steady_height(heights[:, None, None])[0, 0])
    with np.errstate(invalid="ignore"):
        own = heights[(heights > lowest - STEADY_BAND_M) & (heights < lowest + 2.0 * STEADY_BAND_M)]
    return float(np.median(own)) if len(own) else np.nan


def highest_usual(heights: np.ndarray) -> float:
    """The highest height that readings of the top of a standing peg keep returning to.

    The highest height at which ``STEADY_SHARE`` of the readings that have a height
    agree to within ``STEADY_BAND_M``, found the way ``steady_height`` finds the lowest.
    Something held over the peg reads higher but does not keep to one height. NaN
    where no height recurs.
    """
    heights = heights[np.isfinite(heights)]
    return float(-steady_height(-heights[:, None, None])[0, 0]) if len(heights) else np.nan


def top_ceiling(top: np.ndarray, standing: np.ndarray) -> np.ndarray:
    """Per site, the highest height at which the top of a standing peg keeps being read.

    ``top`` is (looks, sites), the heights seen through the patch on the top, and
    ``standing`` marks the looks at which a peg stood there with its side in view.
    Those readings return to one height for each face, and a dark face can be read
    far below the other (see ``learn_faces``), so this is the height of the face that
    reads highest (``highest_usual``). NaN for a site at which no height recurs.
    """
    return np.array([highest_usual(top[standing[:, site], site]) for site in range(top.shape[1])])


def shaded_distance(color: np.ndarray, face: np.ndarray) -> np.ndarray:
    """Color distance of looks from a face, as small as shadow can explain.

    Shadow darkens a surface without otherwise changing its color, and nothing here
    brightens one. Before the distance is taken, each look is therefore brightened
    by the factor, between one and ``1 / DEEPEST_SHADOW``, that brings it nearest to
    the face. ``color`` and ``face`` are (..., 3) and broadcast against each other.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        gain = np.clip((color * face).sum(axis=-1) / (color * color).sum(axis=-1), 1.0, 1.0 / DEEPEST_SHADOW)
    return np.linalg.norm(gain[..., None] * color - face, axis=-1)


def learn_faces(looks: Looks, standing: np.ndarray) -> Faces | None:
    """Work out from all of a camera's looks what the pegs look like to it.

    The face colors are learned from looks at the tops of pegs standing in their
    holes. A look qualifies if it is at a site where a peg was seen standing when
    the board was found, its patch is even, the depth sensor reads the side of the
    peg where it reads it most of the time, and nothing on the top reads higher than
    the top of a standing peg (``top_ceiling``). A peg is in its hole for all but a
    small part of a recording, so those readings are of the peg, and a hand over it
    or an empty hole is left out.

    The top is not held to one height, because the depth sensor can read the two
    faces of one peg at heights far apart. A dark face can read well below a light
    one, as low as an empty hole reads, or give no depth at all, while the side of
    the peg reads the same with either face up. If looks were held to the height
    most of a peg's readings had, the dark face would be left out wherever the light
    one was up for most of the recording, and the board would be read as showing a
    single face.

    Each site then gets its own shade of each face, and the heights the depth sensor
    reports while a peg is there with that face up. On the side this is the lowest
    height that keeps recurring among looks of the face's color (a dark sleeve held
    over a dark peg has the color too, but it is higher and not still). On the top
    it is the highest (``highest_usual``). Only looks in full light are used for the
    shades, so that they are the shades of the faces themselves. A face needs
    ``MIN_LOOKS`` such looks at a site to get its own shade and heights there.
    Without them the site keeps the board's shade of that face, and the heights of
    its other face. Returns None if the camera had fewer than ``MIN_LOOKS`` looks
    that qualify.
    """
    usable = np.isfinite(looks.spread) & np.isfinite(looks.color).all(axis=2)
    if not usable[:, standing].any():
        return None
    # Most looks are at an untouched top. Those no more than twice as uneven as the
    # typical look are tops of either face, or something else that is smooth. Looks
    # across an edge are several times as uneven.
    calm = usable & (looks.spread <= 2.0 * np.median(looks.spread[usable]))
    with np.errstate(invalid="ignore"):
        typical = np.ma.median(np.ma.masked_array(looks.side, ~usable | np.isnan(looks.side)), axis=0).filled(np.nan)
        side_seen = calm & (np.abs(looks.side - typical) <= LEVEL_M)
        at_a_peg = (side_seen & (looks.top <= top_ceiling(looks.top, side_seen) + LEVEL_M))[:, standing]
    if at_a_peg.sum() < MIN_LOOKS:
        return None
    centers, scatter = find_faces(looks.color[:, standing][at_a_peg])
    if len(centers) == 2:
        apart = float(np.linalg.norm(centers[1] - centers[0]))
        match, even = FACE_MATCH * apart, FACE_EVEN * apart
    else:
        # With one face there is no second color to measure against. Three times
        # the scatter takes in all clean looks at that face and little else.
        match, even = 3.0 * scatter, 3.0 * float(np.median(looks.spread[calm]))

    sites = looks.color.shape[1]
    color = np.broadcast_to(centers, (sites, len(centers), 3)).copy()
    top, side = np.full((sites, len(centers)), np.nan), np.full((sites, len(centers)), np.nan)
    for site in range(sites):
        clean = usable[:, site] & (looks.spread[:, site] <= even)
        distance = np.linalg.norm(looks.color[clean, site, None] - centers[None], axis=2)
        for face in range(len(centers)):
            own = (distance.min(axis=1) <= match) & (distance.argmin(axis=1) == face)
            if own.sum() >= MIN_LOOKS:
                color[site, face] = np.median(looks.color[clean, site][own], axis=0)
                top[site, face] = highest_usual(looks.top[clean, site][own])
                side[site, face] = usual_height(looks.side[clean, site][own])
    # A face that never showed cleanly at a site (for example, a peg turned just
    # before the recording ends) is expected at the heights of the site's other face,
    # because it is the same peg in the same hole.
    top, side = (np.where(np.isfinite(levels), levels, levels[:, ::-1]) for levels in (top, side))
    return Faces(color, match, even, top, side)


def name_looks(looks: Looks, faces: Faces) -> np.ndarray:
    """Name what each look shows: a face, no peg, or cannot tell. (instants, sites) int8.

    A face needs the depth sensor and the color to agree. The depth sensor has to
    find the side of the peg where it usually is, which shows that a peg is in the
    hole with nothing in front of it. It also must not read anything on the top
    higher than the top of a standing peg with that face up. A peg held half way in,
    resting crooked on its hole, or hidden under a fingertip of the face's color
    fails this test. A top that reads lower, or not at all, is no reason to doubt
    the face, because a dark face reads that way much of the time (see
    ``learn_faces``).

    How low a dark face reads also changes during a recording. Where one face reads
    lower than the other, its top may therefore read anywhere up to ``LEVEL_M`` below
    where the other face's top reads. Only from there up does a look of its color
    show something over a peg turned the other way, such as a dark fingertip.

    The patch on the top then has to be even and of that face's color, in the light
    or in shadow, and must not also match the other face. "No peg" requires the
    depth sensor to see past both patches. Everything else is "cannot tell".
    """
    with np.errstate(invalid="ignore"):
        distance = shaded_distance(looks.color[:, :, None, :], faces.color[None])  # (instants, sites, faces)
        distance = np.where(np.isfinite(distance), distance, np.inf)
        nearest = distance.argmin(axis=2)
        closest = distance.min(axis=2)
        other = distance.max(axis=2) if distance.shape[2] > 1 else np.full(closest.shape, np.inf)
        usual = lambda levels: np.take_along_axis(levels[None], nearest[..., None], axis=2)[..., 0]  # noqa: E731
        others_top = faces.top[:, ::-1]
        limit = np.where(faces.top < others_top, np.fmax(faces.top, others_top - 2.0 * LEVEL_M), faces.top) + LEVEL_M
        stands = ~(looks.top > usual(limit)) & (np.abs(looks.side - usual(faces.side)) <= LEVEL_M)
        is_face = stands & (looks.spread <= faces.even) & (closest <= faces.match) & (other > faces.match)
        # Whichever face is up, the side of a peg reads at least as high as the lower
        # of the two heights learned for it at that site. The top of a dark face can
        # read as low as the bottom of an empty hole, so the top shows an empty hole
        # only when it reads below the face that reads highest.
        is_gone = ((looks.top < np.fmax.reduce(faces.top, axis=1)[None] - LEVEL_M)
                   & (looks.side < np.fmin.reduce(faces.side, axis=1)[None] - LEVEL_M))
    state = np.full(looks.spread.shape, UNKNOWN, dtype=np.int8)
    state[is_face] = FACE_A + nearest[is_face]
    state[is_gone] = ABSENT
    return state


def same_faces(views: list[np.ndarray]) -> list[np.ndarray]:
    """Make "A" mean the same face for every camera.

    Each camera names the faces on its own, the darker one first. That goes wrong
    when a camera only ever gets a clean look at one of them. The first camera is the
    reference. Another camera's names are swapped when the two disagree more often
    than they agree at the looks where both read a face.
    """
    is_face = lambda states: (states == FACE_A) | (states == FACE_B)  # noqa: E731
    swap = np.array([UNKNOWN, FACE_B, FACE_A, ABSENT], dtype=np.int8)
    out = [views[0]]
    for view in views[1:]:
        both = is_face(views[0]) & is_face(view)
        out.append(swap[view] if (views[0][both] != view[both]).sum() > (views[0][both] == view[both]).sum() else view)
    return out


def combine(views: np.ndarray) -> np.ndarray:
    """One answer from several cameras' answers, (cameras, instants, sites) -> (instants, sites).

    A camera that cannot tell is ignored. If the others agree, that is the answer;
    if they disagree, the answer is "cannot tell".
    """
    told = views != UNKNOWN
    highest = views.max(axis=0)
    lowest = np.where(told, views, ABSENT + 1).min(axis=0)
    return np.where(told.any(axis=0) & (highest == lowest), highest, UNKNOWN).astype(np.int8)


def keep_held(time: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Turn every state that was read for less than ``HOLD_S`` in a row into "cannot tell".

    ``state`` is (instants, sites); a copy is returned.
    """
    out = state.copy()
    for site in range(state.shape[1]):
        column = state[:, site]
        edges = np.concatenate([[0], np.nonzero(column[1:] != column[:-1])[0] + 1, [len(column)]])
        for a, b in zip(edges[:-1], edges[1:]):
            if b > a and column[a] != UNKNOWN and time[b - 1] - time[a] < HOLD_S - 1e-9:
                out[a:b, site] = UNKNOWN
    return out


def run_lengths(time: np.ndarray, values: np.ndarray, step: float, names: dict) -> list[list]:
    """A sequence of readings as ``[from, to, name]`` runs."""
    if len(values) == 0:
        return []
    edges = np.concatenate([[0], np.nonzero(values[1:] != values[:-1])[0] + 1, [len(values)]])
    return [[round(float(time[a]), 3), round(float(time[b - 1] + step), 3), names[int(values[a])]] for a, b in zip(edges[:-1], edges[1:])]


# How having only one camera limits a result. The quality panel already reports that
# only one camera was used for the recording (results.quality_panel). A result
# repeats it only if nothing else keeps it from being measured (``_trusted``).
ONE_CAMERA = "Only one camera saw the board, so no reading of a peg could be checked against a second view."
# Flag on every event at a peg whose face before it was handled is assumed.
UNSEEN_BEFORE = "this peg could not be read before it was handled; it is taken to have begun with the same face up as the others"


def read_late(time: np.ndarray, state: np.ndarray) -> list[int]:
    """Sites that were first read only after the board had begun to change.

    ``state`` is (instants, sites). A site's first reading shows its state at the
    start of the recording only if no change had been seen anywhere by then. A site
    that could not be read until later (hidden, or a top the depth sensor gets no
    reading from) may have been handled in the meantime, so what it showed at the
    start is not known.
    """
    first_read, first_change = {}, []
    for site in range(state.shape[1]):
        told = np.nonzero(state[:, site] != UNKNOWN)[0]
        if len(told):
            first_read[site] = time[told[0]]
            change = np.nonzero(state[told[1:], site] != state[told[:-1], site])[0]
            first_change += [time[told[change[0]]]] if len(change) else []
    return [site for site, when in first_read.items() if when > min(first_change, default=np.inf)]


def site_events(time: np.ndarray, state: np.ndarray, site: int, began: int | None = None) -> list[Event]:
    """Events at one site, from its sequence of combined readings.

    Only readings other than "cannot tell" are compared. A stretch of "cannot tell"
    between two of them becomes the time span of whatever changed across it:

      face, then no peg            lift
      no peg, then the other face  turn
      no peg, then the same face   replace
      face, then the other face    the peg was lifted and turned while hidden: a lift
                                   that is inferred, and a turn, sharing the span

    A peg that comes back without ever having been seen in its hole produces no
    event, because it is unknown whether it was turned. The exception is when
    ``began`` names the face the peg is assumed to have shown before it was first
    read (see ``read_late``). The peg then counts as having shown that face from the
    first instant, and the events that depend on this are flagged ``UNSEEN_BEFORE``.

    Each event records from when until when the state that followed it was read
    (``seen_from_s``, ``seen_until_s``). A lift that was only inferred has no such
    record, because the empty hole was never seen.

    A return is timed at the end of its span: the first moment the peg was seen in
    its hole again. It cannot have been seen there before it was there, and the top
    usually shows as soon as the peg is seated. A lift has no such moment, because
    the fingers hide the peg before it leaves. It is timed at the middle of its span
    until the hand gives a better time. An inferred lift shares its span with the
    peg's return and is timed a third of the way through it. The lift of a peg that
    was not seen before has a span that reaches back to the first instant, so
    neither of those times means anything. It is timed at the end of the span, when
    the following state was first seen.
    """
    told = np.nonzero(state != UNKNOWN)[0]
    read = state[told]
    unseen = began is not None and len(told) > 0 and read[0] != began
    if unseen:
        told, read = np.insert(told, 0, 0), np.insert(read, 0, began)
    change = np.nonzero(read[1:] != read[:-1])[0]
    events: list[Event] = []
    face_before_lift = None
    for n, c in enumerate(change):
        a, b = told[c], told[c + 1]
        before, after = int(read[c]), int(read[c + 1])
        last = told[change[n + 1]] if n + 1 < len(change) else told[-1]
        span = {"earliest": float(time[a]), "latest": float(time[b]), "site": site}
        seen = {"before": "not seen" if unseen and n == 0 else STATE_NAMES[before], "after": STATE_NAMES[after],
                "seen_from_s": float(time[b]), "seen_until_s": float(time[last])}
        back = {**seen, "timed_by": "first sight of the peg back in its hole"}
        # The assumption about the first face applies up to the peg's first return.
        assumed = [UNSEEN_BEFORE] if unseen and (n == 0 or (n == 1 and before == ABSENT)) else []
        if after == ABSENT:
            face_before_lift = before
            if assumed:
                events.append(Event("lift", float(time[b]), flags=assumed, evidence={**seen, "timed_by": "first sight of the empty hole"}, **span))
            else:
                events.append(Event("lift", float(0.5 * (time[a] + time[b])), evidence={**seen, "timed_by": "middle of the span"}, **span))
        elif before == ABSENT:
            if face_before_lift is not None:
                events.append(Event("turn" if after != face_before_lift else "replace", float(time[b]), flags=assumed, evidence=back, **span))
        elif assumed:
            events.append(Event("lift", float(time[b]), confidence=INFERRED, flags=assumed,
                                evidence={"before": "not seen", "after": "not seen", "timed_by": "first sight of the peg"}, **span))
            events.append(Event("turn", float(time[b]), flags=assumed, evidence=back, **span))
        else:
            # Lift and return are two instants somewhere in the span, in that order.
            # With nothing else known about them, the earlier of two such instants
            # lies a third of the way through on average.
            hidden = "hidden by the hand: the peg was not seen out of its hole"
            events.append(Event("lift", float(time[a] + (time[b] - time[a]) / 3.0), confidence=INFERRED, flags=[hidden],
                                evidence={"before": seen["before"], "after": "not seen", "timed_by": "a third of the way through the span"}, **span))
            events.append(Event("turn", float(time[b]), flags=[hidden], evidence=back, **span))
    return events


def pushed(sites: np.ndarray, place: np.ndarray) -> np.ndarray:
    """The peg tops (sites, 3) after the board has been pushed to ``place``.

    ``place`` is (dx, dy, turn in radians about the middle of the grid), measured
    from where the board was found. Other points of the board are turned about their
    own middle. For the board's outline that is the same spot to within a few
    millimeters.
    """
    center = sites[:, :2].mean(axis=0)
    cos, sin = np.cos(place[2]), np.sin(place[2])
    xy = (sites[:, :2] - center) @ np.array([[cos, sin], [-sin, cos]]) + center + np.asarray(place[:2])
    return np.column_stack([xy, sites[:, 2]])


def _tops_per_view(apparatus: dict, serials: list[str], place: np.ndarray) -> dict[str, np.ndarray]:
    """Where each camera's image shows the peg tops with the board at ``place``."""
    tops = pushed(np.asarray(apparatus["sites"], dtype=float), place)
    offsets = apparatus["view_offsets_m"]
    return {serial: tops + np.append(offsets[serial], np.zeros((len(tops), 1)), axis=1) if serial in offsets else tops for serial in serials}


def _tops_in_depth(scene: TableScene, apparatus: dict, place: np.ndarray, t: float) -> int:
    """How many peg tops the depth sensors find with the board at ``place``, counted
    per camera and added up. A top is found where the surface seen through the patch
    on it is at least ``MIN_RISE_M`` above the block and no more than ``LEVEL_M``
    above the height of the tops. Anything higher is something over the peg, such as
    a hand. A patch without a depth reading counts as no top."""
    radius = apparatus["peg_top_radius_m"] or TOP_CORE * apparatus["pitch_m"]
    found = 0
    for serial, tops in _tops_per_view(apparatus, scene.serials, place).items():
        height = _seen_height(scene, serial, top_patch(tops, PROBE_SHARE * radius), scene.depth(serial, t))
        with np.errstate(invalid="ignore"):
            found += int(((height >= apparatus["block_top_m"] + MIN_RISE_M) & (height <= apparatus["peg_top_m"] + LEVEL_M)).sum())
    return found


def _board_place(scene: TableScene, apparatus: dict, near: np.ndarray, t: float) -> tuple[np.ndarray, bool]:
    """Where the board is at time ``t``, searched for around the place ``near``, and
    whether that answer is in doubt.

    Places are (dx, dy, turn in radians) relative to where the board was found. The
    search is the one for round tops in ``locate``, over a wider range, with turns, and
    with all cameras' evidence added up for one common motion. Color alone can be
    fooled by the shadows between the pegs, which repeat at the same spacing as the
    tops. A place farther than ``VIEW_SLACK_M`` from ``near``, which is more than
    color and depth can differ about the same tops, is therefore accepted only if the
    depth sensors find at least as many peg tops there as at ``near``
    (``_tops_in_depth``).

    The answer is in doubt when it lies at the very edge of the search, when more than
    ``HIDDEN_SHARE`` of the peg places are seen bare, or when ``STRAY_PEGS`` or more
    pegs are seen outside the grid. A hand does not empty that many places at once,
    and the board has no pegs out there. Each of these means the board has moved
    farther than the search reaches, where a row of pegs is easily mistaken for its
    neighbor. A camera whose picture at that instant cannot be decoded is left out
    of the search. With no picture at all, the board is taken to be at ``near``, in
    doubt.
    """
    pictures = {serial: scene.color(serial, t) for serial in scene.serials}
    seen = [serial for serial, picture in pictures.items() if picture is not None]
    if not seen:
        return near, True
    sites, pitch = np.asarray(apparatus["sites"], dtype=float), apparatus["pitch_m"]
    reach = int(round(MOVE_REACH_M / VIEW_CELL_M))
    board = _view_region(pushed(sites, near)[:, :2], pitch + MOVE_REACH_M)
    contrasts = [top_contrast(scene.flatten(serial, pictures[serial], board, apparatus["peg_top_m"], VIEW_CELL_M), VIEW_CELL_M, pitch)
                 for serial in seen]
    best, most = near, -1.0
    for turn in near[2] + np.radians(np.arange(-MOVE_TURN_DEG, MOVE_TURN_DEG + 1e-9, 1.0)):
        tops = _tops_per_view(apparatus, seen, np.array([near[0], near[1], turn]))
        shift, found = best_shift(contrasts, [board.cell_of(tops[serial][:, :2], VIEW_CELL_M) for serial in seen], reach)
        if found > most:
            best, most = np.array([near[0] + shift[0] * VIEW_CELL_M, near[1] + shift[1] * VIEW_CELL_M, turn]), found
    if np.hypot(*(best[:2] - near[:2])) > VIEW_SLACK_M and _tops_in_depth(scene, apparatus, best, t) < _tops_in_depth(scene, apparatus, near, t):
        best = near
    at_edge = bool(np.abs(best[:2] - near[:2]).max() > MOVE_REACH_M - VIEW_CELL_M)

    places = pushed(sites, best)[:, :2]
    around = _view_region(places, 2.0 * pitch)
    evidence = peg_evidence(scene.height_map(t, around, MAP_CELL_M), MAP_CELL_M, apparatus["peg_top_m"], apparatus["block_top_m"])
    aim = int(round(PEG_AIM_M / MAP_CELL_M))
    bare = pegs_seen(evidence, around.cell_of(places, MAP_CELL_M), aim)[1]
    beyond = outside_places(places.reshape(apparatus["rows"], apparatus["columns"], 2))
    stray = pegs_seen(evidence, around.cell_of(beyond, MAP_CELL_M), aim)[0]
    return best, at_edge or bare > HIDDEN_SHARE * len(sites) or stray >= STRAY_PEGS


def _apart(place: np.ndarray, other: np.ndarray, slack_m: float = MOVE_NOTICED_M) -> bool:
    """Whether two places of the board, each (dx, dy, turn), differ by more than the
    checks scatter: a shift of ``slack_m`` or more, or a turn of ``MOVE_NOTICED_DEG``
    or more. The caller raises ``slack_m`` when one of the places was found in the
    depth data."""
    return bool(np.hypot(*(place[:2] - other[:2])) >= slack_m or abs(place[2] - other[2]) >= np.radians(MOVE_NOTICED_DEG))


def board_stretches(places: np.ndarray, doubted: np.ndarray) -> list[tuple[int, int, np.ndarray, bool]]:
    """Split the checks of the board's place into stretches during which it stayed put.

    ``places`` is (checks, 3), each row (dx, dy, turn) relative to where the board was
    found, and ``doubted`` says at which checks that answer was in doubt. Each check
    is first replaced by the median of itself and its two neighbors on either side,
    so that one or two odd answers (an arm across most of the board) do not count as
    a push while a real push still shows as a step. A stretch ends where the place
    changes or where the doubt starts or stops. Two stretches on either side of such
    a cut that turn out to share place and doubt are merged. Returns, per stretch,
    the first check, one past the last, the board's place (the median of the
    stretch, or exactly where the board was found if it is not ``_apart`` from it)
    and whether it is in doubt.
    """
    smooth = np.stack([np.median(places[max(0, k - 2):k + 3], axis=0) for k in range(len(places))])
    unsure = np.array([np.median(doubted[max(0, k - 2):k + 3]) > 0.5 for k in range(len(places))])
    place = lambda first, last: np.median(smooth[first:last], axis=0)  # noqa: E731
    cuts = [0]
    for k in range(1, len(places)):
        if unsure[k] != unsure[cuts[-1]] or _apart(smooth[k], place(cuts[-1], k)):
            cuts.append(k)
    spans: list[tuple[int, int]] = []
    for first, last in zip(cuts, cuts[1:] + [len(places)]):
        if spans and unsure[first] == unsure[spans[-1][0]] and not _apart(place(first, last), place(*spans[-1])):
            first = spans.pop()[0]
        spans.append((first, last))
    return [(first, last, place(first, last) if _apart(place(first, last), np.zeros(3)) else np.zeros(3), bool(unsure[first])) for first, last in spans]


def board_course(n_checks: int, follow, look_afresh, same_rows) -> list[tuple[int, int, np.ndarray]]:
    """Where the board was through the recording: the stretches of checks during
    which it stayed in place and can be read, each as (first check, one past the last, place).

    ``follow(begin, near)`` returns the checks from ``begin`` on as the stretches
    that the search around the place ``near`` finds (see ``board_stretches``),
    counted from ``begin``. ``look_afresh(first, last)`` returns the board's place
    as found from the depth data of the checks ``first`` up to ``last`` alone, or
    None if they show no board. ``same_rows(place, other)`` returns whether two
    places differ by less than half a spacing at every peg, so that no peg can be
    mistaken for its neighbor.

    When the search loses the board, or reports that it was pushed, neither result
    is accepted directly. Rows of tops repeat, and with an arm across the board a
    row can be mistaken for its neighbor. (In a simulated push of 85 mm the search
    settled one row off for two seconds without flagging any doubt.) The board is
    searched for again in the depth data of that stretch, which show whole rows or
    none. The outcomes:

    * Not found: the stretch is left unread. There is one exception. If the search
      has the board, without doubt, on the rows it was last read on, and in the next
      stretch finds it, again without doubt, where it was (not ``_apart`` from
      there), the board had not left (a board does not come back on its own), and
      it is read where it was. (A hand over the board can make the search return a
      slightly turned place for a moment.)
    * Found on different rows from the ones the search started from: the search
      starts again from there for the rest of the recording, because a pushed board
      stays where it is until it is pushed again. What the search itself reported does not
      matter. It reaches ``MOVE_REACH_M`` and no further, and for a board beyond
      that it returns the edge of its reach (7 mm short of a simulated push of
      47 mm) or a neighboring row.
    * Found on the rows the search started from, while the search has it on others:
      the search has gone wrong. The board is read where the depth data show it, or
      where it was last read if they show it less than ``VIEW_SLACK_M`` and
      ``MOVE_NOTICED_DEG`` from that.
    * Found on the rows where the search has it: the search's answer is kept,
      because it is the more precise of the two (the depth data placed a simulated
      board up to 6 mm and 3 degrees off).
    """
    stretches: list[tuple[int, int, np.ndarray]] = []
    begin, near, at = 0, np.zeros(3), np.zeros(3)  # where the search starts from, and where the board was last read
    found_at_begin = None  # the result of the fresh look that the search was last started from
    while begin < n_checks:
        found = follow(begin, near)
        for k, (first, last, place, in_doubt) in enumerate(found):
            first, last = begin + first, begin + last
            if in_doubt or _apart(place, at):
                fresh = found_at_begin if first == begin and found_at_begin is not None else look_afresh(first, last)
                if fresh is None:
                    back_after = k + 1 < len(found) and not found[k + 1][3] and not _apart(found[k + 1][2], at)
                    if in_doubt or not back_after or not same_rows(place, at):
                        continue
                    place = at
                elif not same_rows(fresh, near):
                    begin, near, at, found_at_begin = first, fresh, fresh, fresh
                    break
                elif not same_rows(place, fresh):
                    place = fresh if _apart(fresh, at, VIEW_SLACK_M) else at
            if stretches and stretches[-1][1] == first and np.array_equal(stretches[-1][2], place):
                first = stretches.pop()[0]  # the same place as just before: one stretch
            stretches.append((first, last, place))
            at = place
        else:
            break
    return stretches


def _follow(scene: TableScene, apparatus: dict, near: np.ndarray, checks: np.ndarray) -> list[tuple[int, int, np.ndarray, bool]]:
    """The board's place at each of the instants ``checks``, looked for around ``near``,
    as the stretches during which it stayed put (see ``board_stretches``)."""
    if len(checks) == 0:
        return []
    found = [_board_place(scene, apparatus, near, float(t)) for t in checks]
    return board_stretches(np.array([place for place, _ in found]), np.array([doubt for _, doubt in found]))


def _relocate(scene: TableScene, region: Region, apparatus: dict, times: np.ndarray) -> np.ndarray | None:
    """The board's new place, when it is not where it was searched for.

    The board is located from scratch, as in ``locate``, in the depth data of the
    given instants alone. Returns its place relative to where it was first found, or None
    if those instants show no board with the same rows and columns of pegs.
    """
    looks = times[np.unique(np.linspace(0, len(times) - 1, LOOKS).astype(int))]
    found = grid_in(np.stack([scene.height_map(float(t), region, MAP_CELL_M) for t in looks]), region)
    shape = (apparatus["rows"], apparatus["columns"])
    if found is None or found[0].standing.shape != shape:
        return None
    return place_between(np.asarray(apparatus["sites"], dtype=float)[:, :2].reshape(*shape, 2), found[0].nodes().reshape(*shape, 2))


def _read_recording(scene: TableScene, skeleton: Skeleton3D, apparatus: dict) -> tuple[np.ndarray, dict[str, np.ndarray], bool, list[dict]]:
    """Read every peg throughout the recording, following the board if it is pushed.

    Returns the instants, each camera's reading of every site at every instant,
    whether two different faces were seen, and where the board was: one entry per
    stretch during which it stayed put and could be read, as ``{"from_s", "to_s",
    "shift_m", "turn_rad"}``.
    """
    start, end = scene.recording.overlap
    time = np.arange(start, end, READ_STEP_S)
    radius = apparatus["peg_top_radius_m"] or TOP_CORE * apparatus["pitch_m"]
    standing = np.asarray(apparatus["standing"], dtype=bool)
    looks = {serial: Looks.blank(len(time), len(standing)) for serial in scene.serials}

    checks = np.arange(start, end, TRACK_STEP_S)
    region = _search_region(scene, skeleton)
    sites = np.asarray(apparatus["sites"], dtype=float)

    def same_rows(place: np.ndarray, other: np.ndarray) -> bool:
        """Whether two places of the board differ by less than half a spacing at every peg."""
        return bool(np.linalg.norm(pushed(sites, place) - pushed(sites, other), axis=1).max() < 0.5 * apparatus["pitch_m"])

    stretches = board_course(len(checks), lambda begin, near: _follow(scene, apparatus, near, checks[begin:]),
                             lambda first, last: _relocate(scene, region, apparatus, checks[first:last]), same_rows)

    # The board is read where it is at the time. Between the last check that found
    # it in one place and the first that found it in the next, it was moving or its
    # place is not known, so nothing is read.
    stayed: list[dict] = []
    for first, last, place in stretches:
        when = (time >= (start if first == 0 else checks[first])) & (time <= (end if last == len(checks) else checks[last - 1]))
        tops = _tops_per_view(apparatus, scene.serials, place)
        for serial in scene.serials:
            looks[serial].fill(when, _look(scene, serial, tops[serial], apparatus["block_top_m"], radius, time[when]))
        # A push happened somewhere between the two checks either side of it.
        stayed.append({"from_s": round(float(start if first == 0 else 0.5 * (checks[first - 1] + checks[first])), 3),
                       "to_s": round(float(end if last == len(checks) else 0.5 * (checks[last - 1] + checks[last])), 3),
                       "shift_m": [round(float(place[0]), 4), round(float(place[1]), 4)], "turn_rad": round(float(place[2]), 4)})

    views, two_faces = {}, False
    for serial in scene.serials:
        faces = learn_faces(looks[serial], standing)
        views[serial] = name_looks(looks[serial], faces) if faces is not None else np.full(looks[serial].spread.shape, UNKNOWN, np.int8)
        two_faces = two_faces or (faces is not None and faces.color.shape[1] == 2)
    return time, views, two_faces, stayed


# ---------------------------------------------------------------------------------
# The hand
# ---------------------------------------------------------------------------------


def palm_up(xyz: np.ndarray, side: str) -> np.ndarray:
    """How far the palm faces the ceiling, per instant: 1 straight up, -1 straight down.

    ``xyz`` is (instants, 21, 3). The normal of the triangle wrist, index knuckle,
    little-finger knuckle points out of the palm on a right hand and out of the back
    of a left hand.
    """
    normal = np.cross(xyz[:, 5] - xyz[:, 0], xyz[:, 17] - xyz[:, 0])
    with np.errstate(invalid="ignore"):
        up = normal[:, 2] / np.linalg.norm(normal, axis=1)
    return up if side == "right" else -up


def down_at_peg(time: np.ndarray, tips: np.ndarray, peg: np.ndarray, reach_m: float, earliest: float, latest: float) -> np.ndarray:
    """At which instants of a span the fingers were down at a peg: their positions in ``time``.

    ``tips`` is (instants, fingertips, 3) and ``peg`` the center of the peg's top. The
    fingertips within ``reach_m`` of the peg's axis are the ones on the peg. While the
    peg is in its hole they cannot get lower than where they grip it. They were
    therefore down at the peg whenever the lowest of them was within ``GRIP_SLACK_M``
    of its lowest height in the span. Empty when no fingertip was tracked at the peg.
    """
    with np.errstate(invalid="ignore"):
        on_peg = np.linalg.norm(tips[:, :, :2] - peg[:2], axis=2) <= reach_m
    on_peg &= ((time >= earliest) & (time <= latest))[:, None]
    height = np.where(on_peg, tips[:, :, 2], np.inf).min(axis=1)
    if not np.isfinite(height).any():
        return np.zeros(0, dtype=int)
    return np.nonzero(height <= height.min() + GRIP_SLACK_M)[0]


def lift_instant(time: np.ndarray, tips: np.ndarray, peg: np.ndarray, reach_m: float, earliest: float, latest: float,
                 back_too: bool = False) -> float | None:
    """When the fingers that held a seated peg began to rise with it.

    The lift begins when the fingers leave the height at which they grip the seated
    peg. The answer is the last instant of the span at which they were down at it
    (see ``down_at_peg``, which gets the same arguments).

    ``back_too`` means the span also holds the peg's return: it was lifted, turned
    and put back without being seen out of its hole. The fingers may then be that low
    twice, once gripping the peg and once seating it, with the time the peg was out
    in between. That time is taken to be the longest stretch without a low instant,
    if it is longer than ``HOLD_S`` (a shorter one is a gap in the tracking), and
    the answer is the last low instant before it. Where the fingers were that low
    only once, the answer is still the last low instant of the span.
    (On the demo recording, with every peg read as if its turn had been hidden, this
    puts all 16 lifts within 0.03 s of the span seen in the video. Using the last
    low instant alone misses six of them by 0.1 to 1.7 s.)

    None when no fingertip was tracked at the peg during the span.
    """
    low = down_at_peg(time, tips, peg, reach_m, earliest, latest)
    if not len(low):
        return None
    apart = np.diff(time[low])
    if back_too and len(apart) and apart.max() > HOLD_S + 1e-9:
        return float(time[low[np.argmax(apart)]])
    return float(time[low[-1]])


def handled_about(time: np.ndarray, tips: np.ndarray, peg: np.ndarray, reach_m: float, earliest: float, latest: float) -> float | None:
    """An instant at which a peg whose turn was hidden was in the hand, for putting the pegs in order.

    One hand handles one peg at a time, so any instant during a peg's own handling
    puts it in the right place among the others. The time of its lift may not be
    such an instant. The span of a hidden turn often includes the handling of a
    neighboring peg, and during that time the fingers that are not gripping hang
    down beside this peg, before its own turn or after it. The midpoint between the
    first and the last instant at which fingers were down at the peg (see
    ``down_at_peg``, which gets the same arguments) lies within its own handling, or
    at the edge of it, in either case.

    None when no fingertip was tracked at the peg during the span.
    """
    low = down_at_peg(time, tips, peg, reach_m, earliest, latest)
    return float(0.5 * (time[low[0]] + time[low[-1]])) if len(low) else None


def _rest_length(time: np.ndarray) -> int:
    """How many of the evenly spaced instants ``time`` span ``STOPWATCH_S``, both ends counted."""
    return int(round(STOPWATCH_S / float(time[1] - time[0]))) + 1 if len(time) > 1 else 2


def at_rest(time: np.ndarray, palm: np.ndarray) -> np.ndarray:
    """At which instants a hand had been resting for the last ``STOPWATCH_S``: (instants,) bool.

    ``palm`` is the middle of the palm, (instants, 3), NaN where it was not tracked, on
    the evenly spaced instants ``time``. The hand rested if, throughout that time,
    the palm stayed within ``REST_M`` of its median position. The test uses where
    the palm is, not how far it is from the peg, because a hand that swings around
    the board keeps its distance without being at rest. A gap in tracking makes the
    answer False.
    """
    samples = _rest_length(time)
    rested = np.zeros(len(time), dtype=bool)
    if samples <= len(time):
        windows = np.lib.stride_tricks.sliding_window_view(palm, samples, axis=0)  # (ends, 3, samples)
        with np.errstate(invalid="ignore"):  # a window with a gap in it compares False
            rested[samples - 1:] = np.linalg.norm(windows - np.median(windows, axis=2, keepdims=True), axis=1).max(axis=1) <= REST_M
    return rested


def reach_onset(time: np.ndarray, palm: np.ndarray, at_board: np.ndarray, peg: np.ndarray, lifted_s: float,
                touched_s: float) -> tuple[float, float, str, float | None] | None:
    """When the hand set off for the first peg of an attempt.

    ``palm`` is the middle of the palm at each instant, (instants, 3), NaN where the
    hand was not tracked, and ``at_board`` says at which instants the hand was at the
    board: over the block, or with a joint at the first peg. ``peg`` is the top of
    that peg, which was last seen untouched at ``touched_s`` and lifted at
    ``lifted_s``.

    The hand is examined from the lift back to the last gap in its track longer than
    ``STOPWATCH_S``; a shorter gap cannot hide a rest. Within that stretch, it set off

    * from the last place away from the board where it rested (see ``at_rest``). A
      pause at the board does not count as that place, because hands hover there
      and close in on a peg without having stopped;
    * otherwise, if its track begins at the board and stays there, from the last
      place at the board where it paused before the peg was touched. As far as the
      track shows, it had been at the board all along;
    * otherwise, at the beginning of the approach that brought it to the board.
      From its arrival there, the hand is followed back in time for as long as it
      was never more than ``REST_M`` nearer to the peg than its farthest point after
      that, and the approach began where it was farthest. Movement at the board
      does not count as a new approach: a hand may draw back a little from the
      first peg and close in on it again before lifting it.

    The hand left a resting place, or the farthest point, between the last instant it
    was within ``HAND_NOISE_M`` of it and the first instant it was more than
    ``REST_M`` away. For the farthest point both are differences in the distance to
    the peg. If the approach goes back to where the track begins, the hand was first
    tracked when it was already on its way, at some unknown moment after it set off.
    It had just come into the picture, or had been too still or too dark to be
    found. If the track begins at the board and shows no pause there, no approach
    was seen at all. The hand may have set off before the track began, or waited at
    the board for any part of the time until the lift.

    A hand that stops short of the board for ``STOPWATCH_S`` or more is therefore
    timed from the end of that stop, because it looks the same as a hand that waited
    there. A hand that came to the board from elsewhere and paused there before it
    touched the peg is timed from where it came from. The pause is reported, because
    it may have been a wait for the start signal.

    Returns ``(earliest, latest, how, paused_until)``. ``how`` is one of "left a
    rest", "turned toward the peg", "first tracked" and "first tracked at the
    board". A hand that set off from a pause at the board is "left a rest" too. For
    the last two, ``earliest`` is the beginning of the stretch examined, and for the
    last one ``latest`` is the last instant the hand was tracked up to the lift.
    ``paused_until`` is the first instant at which a hand that had set off from
    elsewhere was more than ``REST_M`` from its last pause at the board, if that was
    after it set off. It is None if the hand did not pause there, or set off from
    the board. The whole result is None if the hand was not tracked at any instant
    up to the lift.
    """
    tracked = np.nonzero(np.isfinite(palm).all(axis=1) & (time <= lifted_s))[0]
    if len(tracked) == 0:
        return None
    gaps = np.nonzero(np.diff(time[tracked]) > STOPWATCH_S)[0]
    first, arrived = tracked[gaps[-1] + 1] if len(gaps) else tracked[0], tracked[-1]
    samples = _rest_length(time)

    def left(ends: np.ndarray) -> tuple[float, float] | None:
        """The two instants between which the hand left the last of the rests that end
        at the instants marked in ``ends``. A rest it stayed at until the lift is skipped."""
        for end in np.nonzero(ends)[0][::-1]:
            since = end - samples + 1
            with np.errstate(invalid="ignore"):
                apart = np.linalg.norm(palm[since:arrived + 1] - np.median(palm[since:end + 1], axis=0), axis=1)
            gone = np.nonzero(apart > REST_M)[0]
            if len(gone):
                there = np.nonzero(apart[:gone[0]] <= HAND_NOISE_M)[0]
                return float(time[since + (there[-1] if len(there) else 0)]), float(time[since + gone[0]])
        return None

    rested = at_rest(time, palm)
    rested[:min(first + samples - 1, len(time))] = False  # a rest has to lie within this part of the track
    # Whether the hand was at the board at any instant of the half second before each instant.
    lately_there = np.convolve(at_board, np.ones(samples), mode="full")[:len(time)] > 0
    away, paused = left(rested & ~lately_there & (time <= lifted_s)), left(rested & at_board & (time <= touched_s))
    if away is not None:
        return *away, "left a rest", paused[1] if paused is not None and paused[1] > away[1] else None

    reached = arrived  # when it came to the board to stay, or the lift if it was never there
    while reached > first and lately_there[reached]:
        reached -= 1
    reached += int(np.argmax(at_board[reached:arrived + 1]))
    if reached == first and at_board[first]:
        if paused is not None:
            return *paused, "left a rest", None
        return float(time[first]), float(time[arrived]), "first tracked at the board", None

    with np.errstate(invalid="ignore"):
        distance = np.linalg.norm(palm - peg, axis=1)
    start, farthest = reached, distance[reached]
    while start > first and not distance[start - 1] < farthest - REST_M:  # an instant without tracking is skipped
        start -= 1
        farthest = np.fmax(farthest, distance[start])
    nearer = start + np.nonzero(distance[start:reached + 1] < farthest - REST_M)[0]
    under_way = nearer[0] if len(nearer) else reached
    paused_until = paused[1] if paused is not None and paused[1] > time[under_way] else None
    if start == first:
        return float(time[first]), float(time[under_way]), "first tracked", paused_until
    still_far = start + np.nonzero(distance[start:under_way + 1] >= farthest - HAND_NOISE_M)[0][-1]
    return float(time[still_far]), float(time[under_way]), "turned toward the peg", paused_until


def _palm(hand: Hand3D) -> np.ndarray:
    """Middle of the palm per instant, (instants, 3); NaN where no joint of the palm is tracked."""
    palm = hand.xyz[:, list(PALM)]
    known = np.isfinite(palm).all(axis=2)
    center = np.where(known[..., None], palm, 0.0).sum(axis=1) / np.maximum(known.sum(axis=1), 1)[:, None]
    return np.where(known.any(axis=1)[:, None], center, np.nan)


def _span_m(skeleton: Skeleton3D, index: int) -> float:
    """The span of one of the skeleton's hands (the largest distance between two of its palm joints), meters.

    This is the hand's own span if two cameras measured it at ``SIZE_SAMPLES``
    instants or more, which is how many the tracker needs to tell two hands apart
    by size. Otherwise it is the span of the recording's hands
    (``Skeleton3D.hand_size_m``).
    """
    hand = skeleton.hands[index]
    return hand.size_m if hand.size_samples >= SIZE_SAMPLES else skeleton.hand_size_m


def over_block(xyz: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """At which instants a hand was over the block, seen from above: most of its
    tracked joints inside the block's outline. ``xyz`` is (instants, 21, 3) and
    ``corners`` the outline's corners in order."""
    inside = _inside(corners[:, :2], xyz[..., :2].reshape(-1, 2)).reshape(xyz.shape[:2])
    return inside.sum(axis=1) > 0.5 * np.isfinite(xyz).all(axis=2).sum(axis=1)


def _hand_at(skeleton: Skeleton3D, peg: np.ndarray, earliest: float, latest: float) -> tuple[int | None, float]:
    """Which hand was at a peg between two instants: its index in ``skeleton.hands``
    and how near its nearest joint came, in meters. (None, ...) if none came within reach."""
    inside = (skeleton.time >= earliest) & (skeleton.time <= latest)
    best, nearest = None, HAND_REACH_M
    for index, hand in enumerate(skeleton.hands):
        apart = np.linalg.norm(hand.xyz[inside] - peg, axis=2)
        if np.isfinite(apart).any() and np.nanmin(apart) < nearest:
            best, nearest = index, float(np.nanmin(apart))
    return best, nearest


def _attach_hands(events: list[Event], pegs: dict[int, np.ndarray], skeleton: Skeleton3D, grip_reach_m: float) -> dict[int, int]:
    """Record which hand was at each event's peg, and use that hand to time a lift inside its span.

    ``pegs`` gives the top of each event's peg at the time, by ``id(event)``. Returns,
    for the events that had a hand at the peg, ``id(event)`` -> the hand's index in
    ``skeleton.hands``. A hand whose side is not known still times a lift; the event
    then names no side.
    """
    at_peg: dict[int, int] = {}
    for event in events:
        index, nearest = _hand_at(skeleton, pegs[id(event)], event.earliest, event.latest)
        if index is None:
            continue
        hand = skeleton.hands[index]
        at_peg[id(event)] = index
        event.hand = hand.side if hand.side in ("left", "right") else None
        event.evidence["hand_gap_mm"] = round(nearest * 1000.0)
        # A lift that was only inferred shares its span with the peg's return. If the
        # peg also could not be read beforehand, the span reaches back to the first
        # instant. The fingers have passed this place too often in that time to say
        # which visit took the peg out, so the time from the board is kept.
        hidden = event.confidence == INFERRED
        if event.kind == "lift" and not (hidden and UNSEEN_BEFORE in event.flags):
            at_peg_then = (skeleton.time, hand.xyz[:, list(FINGERTIPS)], pegs[id(event)], grip_reach_m, event.earliest, event.latest)
            instant = lift_instant(*at_peg_then, back_too=hidden)
            if instant is not None:
                event.time, event.evidence["timed_by"] = instant, "fingers starting to rise from the peg"
                if hidden:
                    event.evidence["handled_about_s"] = handled_about(*at_peg_then)
    return at_peg


def _inside(corners: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which (x, y) points lie inside a convex outline given by its corners in order."""
    edges = np.roll(corners, -1, axis=0) - corners
    offsets = points[:, None] - corners[None]
    side = np.sign(edges[None, :, 0] * offsets[..., 1] - edges[None, :, 1] * offsets[..., 0])
    return np.abs(side.sum(axis=1)) == len(corners)


def _lasted(time: np.ndarray, doing: np.ndarray) -> bool:
    """Whether something was seen at ``HOLD_S`` worth of instants in a row; ``doing`` marks the instants it was seen at."""
    return bool(keep_held(time, doing[:, None].astype(np.int8)).any())


def _suggest_penalties(events: list[Event], skeleton: Skeleton3D, at_peg: dict[int, int], sides: dict[int, str],
                       outlines: dict[int, np.ndarray]) -> None:
    """Flag events at which something suggests a penalty, for the clinician to check.

    Nothing here changes a score. The suggestions are: the palm of the hand that held
    the peg turned upward while the peg was out of its hole; another hand low over
    the block during that time; and a peg that came back unturned. ``sides`` gives
    the side of each hand known to be a left or a right one, by its index in
    ``skeleton.hands``, and ``outlines`` gives the block's corners at the time of
    each event, by ``id(event)``.

    Something a hand did counts once it was tracked doing it for ``HOLD_S`` in a
    row, as with the states of the board. A single instant is as likely to be a
    tracking error.

    The way a palm faces is read only where two cameras placed the three joints it
    is computed from. A single camera places a joint along its line of sight by the
    depth reading there, so the palm of a hand it sees end-on can come out at any
    tilt. A wrist held bent back is such a case: the wrist comes out too near the
    index knuckle, and the palm can read as facing up while the back of the hand is
    toward the camera.

    A second track is not necessarily a second hand. One hand can be in the list
    more than once: lost and found again, or detected a second time beside itself.
    A track therefore counts as another hand only at instants when the holder's
    track is seen too and the middle of the track's palm is more than
    ``OTHER_HAND_SPANS`` of the smaller hand's span from the middle of the holder's.
    The palms of two hands cannot be nearer to each other than that without
    overlapping.
    """
    for lift in (e for e in events if e.kind == "lift"):
        back = next((e for e in events if e.site == lift.site and e.kind != "lift" and e.time >= lift.time), None)
        if back is None:
            continue
        held = (skeleton.time >= lift.time) & (skeleton.time <= back.time)
        holder = at_peg.get(id(back), at_peg.get(id(lift)))
        outline = outlines[id(back)]
        if holder in sides:
            hand = skeleton.hands[holder]
            with np.errstate(invalid="ignore"):
                upward = held & (hand.state[:, [0, 5, 17]] == TWO_VIEWS).all(axis=1) & (palm_up(hand.xyz, sides[holder]) > PALM_UP)
            if _lasted(skeleton.time, upward):
                back.flags.append("possible supination: the palm faced upward while this peg was out of its hole (suggestion, please check)")
        for index, hand in enumerate(skeleton.hands):
            if holder is None or index == holder:
                continue
            apart_m = OTHER_HAND_SPANS * min(_span_m(skeleton, holder), _span_m(skeleton, index))
            with np.errstate(invalid="ignore"):
                other = np.nonzero(held & (np.linalg.norm(_palm(hand) - _palm(skeleton.hands[holder]), axis=1) > apart_m))[0]
                joints = hand.xyz[other]
                low_over_block = (_inside(outline[:, :2], joints[..., :2].reshape(-1, 2)).reshape(joints.shape[:2])
                                  & (joints[..., 2] < outline[0, 2] + HAND_REACH_M)).any(axis=1)
            at_board = np.zeros(len(skeleton.time), dtype=bool)
            at_board[other] = low_over_block
            if _lasted(skeleton.time, at_board):
                back.flags.append("possible help: another hand was at the board while this peg was out of its hole (suggestion, please check)")
                break
        if back.kind == "replace":
            back.flags.append("possible dropped peg: it came back with the same face up (suggestion, please check)")


# ---------------------------------------------------------------------------------
# Putting the result together
# ---------------------------------------------------------------------------------


def analyze(scene: TableScene, skeleton: Skeleton3D, apparatus: dict, review: dict, rules: dict | None = None) -> TaskResult:
    """Read the test off the recording.

    ``rules`` holds the test rules a clinic has set; the one that concerns this test
    is ``"fdt_time_limit_s"``, after how many seconds the test is stopped.
    """
    time, views, two_faces, stayed = _read_recording(scene, skeleton, apparatus)
    return interpret(time, views, skeleton, apparatus, review, two_faces, stayed, (rules or {}).get("fdt_time_limit_s", TIME_LIMIT_S))


def agreed_states(time: np.ndarray, views: dict[str, np.ndarray]) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """The cameras' readings under common names: their combination, and each camera's own.

    "A" is made to mean the same face for every camera, and then to be the face most
    pegs show when first seen. A state has to hold for ``HOLD_S`` to count, both in
    the combination and in each camera's own readings.
    """
    is_face = lambda states: (states == FACE_A) | (states == FACE_B)  # noqa: E731
    named = same_faces(list(views.values()))
    state = keep_held(time, combine(np.stack(named)))
    starts = [column[is_face(column)][0] for column in state.T if is_face(column).any()]
    if starts and np.mean(np.array(starts) == FACE_B) > 0.5:
        swap = np.array([UNKNOWN, FACE_B, FACE_A, ABSENT], dtype=np.int8)
        state, named = swap[state], [swap[view] for view in named]
    return state, {serial: keep_held(time, view) for serial, view in zip(views, named)}


def events_from(time: np.ndarray, state: np.ndarray, held: dict[str, np.ndarray], late: list[int]) -> list[Event]:
    """All events of the board, each with the cameras that saw the state it led to.

    The sites in ``late`` (see ``read_late``) are taken to have begun with face A up,
    the face most pegs show when first seen, because a test starts from a board whose
    pegs all show the same face. An event is confirmed when two cameras, each on its own,
    read the state it led to at some time before the peg changed again.
    """
    events = [e for site in range(state.shape[1]) for e in site_events(time, state[:, site], site, FACE_A if site in late else None)]
    for event in events:
        if "seen_from_s" in event.evidence:
            a, b = np.searchsorted(time, event.evidence["seen_from_s"]), np.searchsorted(time, event.evidence["seen_until_s"]) + 1
            event.evidence["seen_by"] = [serial for serial, own in held.items() if (own[a:b, event.site] == state[a, event.site]).any()]
            event.confidence = CONFIRMED if len(event.evidence["seen_by"]) >= 2 else SINGLE
    return events


def split_attempts(events: list[Event], showing: dict[int, str]) -> list[list[Event]]:
    """Divide the events, in time order, into attempts at the test.

    The test starts from a board whose pegs all show the same face, and a pass over
    the board is over when they all show one face again: the other face when every
    peg was turned, the same face when what was turned has been turned back, as
    after a demonstration. Whatever is lifted after that belongs to the next
    attempt. A practice run followed by the timed test therefore gives two attempts,
    the second turning the pegs back to the face they began with. A peg turned twice
    in the middle of a pass does not end it, because the others still differ.

    ``showing`` is the face each readable peg shows when the recording starts. A
    lift that is timed before all pegs show one face again, but has no return yet,
    opens the next attempt. (The hand times a lift, while a return is timed only
    when the peg is seen.)
    """
    showing = dict(showing)
    attempts: list[list[Event]] = [[]]
    for event in events:
        attempts[-1].append(event)
        if event.kind != "turn":
            continue
        showing[event.site] = event.evidence["after"]
        if len(set(showing.values())) == 1:
            current = attempts[-1]
            still_out = [e for n, e in enumerate(current) if e.kind == "lift" and not any(r.site == e.site and r.kind != "lift" for r in current[n + 1:])]
            attempts[-1] = [e for e in current if not any(e is o for o in still_out)]
            attempts.append(still_out)
    return [attempt for attempt in attempts if attempt]


@dataclass
class Tally:
    """How far one attempt at the test got."""

    turned_at: dict[int, Event]  # site -> the turn that left its peg turned
    taken_up: dict[int, Event]  # site -> the lift that began that turn, where one was seen or inferred
    order: list[int]  # the turned sites in the order their pegs were taken up
    turned_back: list[int]  # sites whose peg was turned and does not show the turned face at the end
    waiting: list[int]  # sites whose peg does not show the turned face at the end, turned back or never turned
    done_before: list[int]  # sites that showed the turned face when the attempt began
    unread: list[int]  # sites that could not be read at any time, so it is not known whether they were turned
    before_start: list[int]  # sites left turned by a turn that was over before the start the clinician entered
    after_end: list[int]  # sites left unturned because their turn came after the end the clinician entered
    turns: int  # how many turns there were inside the clinician's start and end (all of them if none was entered)


def tally(attempt: list[Event], showing: dict[int, str], n_sites: int, unread: list[int] = (),
          said: tuple[float | None, float | None] = (None, None)) -> Tally:
    """Which pegs an attempt turned, in what order, and which it did not.

    ``showing`` is the face each readable peg showed when the attempt began, and
    ``unread`` lists the sites that were never read at all. The face the attempt
    turns the pegs to is the one its first turn led to. A peg counts as turned when
    it began with the other face and shows this one after the attempt's last turn of
    it. A peg that showed that face from the beginning had been turned earlier, which
    means the recording started with the test under way.

    ``said`` holds the start and the end the clinician entered for the attempt, if
    any. They limit what is counted. A peg that was certainly turned before that
    start counts as showing the turned face when the trial began, and a turn that
    certainly came after that end is not part of the trial. "Certainly" is judged by
    the span of the turn. An end set while the last peg was hidden under the hand
    removes nothing, because the peg may have been back by then. An end set while
    its hole was still seen empty leaves that peg unturned.

    Each turned peg is given the lift that began its turn: the last lift of that peg
    before the turn.
    """
    turns = [e for e in attempt if e.kind == "turn"]
    # Times are reported to the millisecond and are compared as reported. If the
    # start and the end of a reported attempt are entered back as the clinician's
    # choice, the attempt stays as it was.
    early = [e for e in turns if said[0] is not None and round(e.latest, 3) < said[0]]
    overdue = [e for e in turns if said[1] is not None and round(e.earliest, 3) > said[1]]
    showing = showing | {e.site: e.evidence["after"] for e in early}
    counted = [e for e in turns if not any(e is other for other in early + overdue)]
    out = Tally({}, {}, [], [], [], [], [], [], [], len(counted))
    for turn in turns:
        turn.evidence.pop("order", None)  # the order is assigned below, to the turns that count
    for site in range(n_sites):
        own = [e for e in counted if e.site == site]
        shows = own[-1].evidence["after"] if own else showing.get(site)
        if site in unread:
            out.unread.append(site)
        elif not turns or shows != turns[0].evidence["after"]:
            out.waiting.append(site)
            if own:
                out.turned_back.append(site)
            if any(e.site == site for e in overdue):
                out.after_end.append(site)
        elif showing[site] == shows:
            out.done_before.append(site)
            if any(e.site == site for e in early):
                out.before_start.append(site)
        else:
            out.turned_at[site] = own[-1]
            lifts = [e for e in attempt if e.kind == "lift" and e.site == site and e.time <= own[-1].time]
            if lifts:
                out.taken_up[site] = max(lifts, key=lambda e: e.time)
    # The order follows the lifts, not the returns. The hand times a lift, while a
    # return is timed when the peg is first seen again, which can be well after a
    # later peg's return. A lift that was hidden together with its return is ordered
    # by an instant at which its peg was in the hand (see ``handled_about``).
    def taken_up_at(site: int) -> float:
        lift = out.taken_up.get(site)
        return out.turned_at[site].time if lift is None else lift.evidence.get("handled_about_s", lift.time)

    out.order = sorted(out.turned_at, key=taken_up_at)
    for rank, site in enumerate(out.order, start=1):
        out.turned_at[site].evidence["order"] = rank
    return out


def scored_attempt(attempts: list[list[Event]], tallies: list[Tally], said_start: float | None, said_end: float | None) -> int:
    """Which attempt is reported as the trial: its index in ``attempts``.

    By default it is the last attempt that left a peg turned (a peg lifted and put
    back after the test, or turned and turned back, is not the test), or the last
    attempt of all if none did. An end entered by the clinician selects the last
    attempt in which a peg had come back by then: the attempt under way at that
    moment or, between two attempts, the earlier one. If no peg had come back by
    then, it selects the first attempt. An attempt that had only lifted its first
    peg does not count as under way here, because that lift can be timed before the
    last return of the previous attempt, which is seen late. A start alone selects
    the first attempt whose last event came after it, or the last attempt if there
    is none. When both are entered, the end decides.
    """
    if said_end is not None:
        # Compared to the millisecond, as times are reported, so that the end of a
        # reported attempt, entered back as the clinician's choice, selects that attempt.
        begun = [n for n, attempt in enumerate(attempts) if any(e.kind != "lift" and round(e.time, 3) <= said_end for e in attempt)]
        return begun[-1] if begun else 0
    if said_start is not None:
        going = [n for n, attempt in enumerate(attempts) if attempt[-1].time > said_start]
        return going[0] if going else len(attempts) - 1
    lasting = [n for n, done in enumerate(tallies) if done.turned_at]
    return lasting[-1] if lasting else len(attempts) - 1


def _why_not_counted(event: Event, attempt: list[Event], reported: bool, done: Tally, trial: Trial, others: set[int]) -> str:
    """Why an event that is not an item of the score does not count, for ``evidence["why_not_counted"]``.

    ``attempt`` holds the events of the attempt it belongs to, and ``reported`` says
    whether that is the attempt reported as the trial. ``done`` is the tally of the
    reported attempt and ``trial`` its timed part. ``others`` holds the events made
    by another person's hand, by ``id``. An event of another attempt is before the
    timed part or after it. If it falls inside the timed part, or the relevant end
    of the timed part is not known, the reason is that it belongs to another
    attempt. In the reported attempt a lift gets the reason of the return that
    followed it. A lift with no return was not seen back, or came after the end the
    clinician entered. A return is judged first by the start and the end the
    clinician entered, as in ``tally``, and then by what became of its peg. If
    only the return came after that end, the lift gets ``BACK_AFTER_END`` and the
    return ``AFTER_END``.
    """
    if id(event) in others:
        return BY_ANOTHER_PERSON
    if not reported:
        if trial.start is not None and event.time < trial.start:
            return BEFORE_START
        if trial.end is not None and event.time > trial.end:
            return AFTER_END
        return OTHER_ATTEMPT

    lift = None
    if event.kind == "lift":
        at = next(n for n, e in enumerate(attempt) if e is event)
        back = next((e for e in attempt[at + 1:] if e.site == event.site), None)
        if back is None:
            return AFTER_END if trial.end_source == "clinician" and event.time > trial.end else NOT_BACK
        if id(back) in others:
            return BY_ANOTHER_PERSON
        lift, event = event, back
    if trial.start_source == "clinician" and round(event.latest, 3) < trial.start:
        return BEFORE_START
    if trial.end_source == "clinician" and round(event.earliest, 3) > trial.end:
        return BACK_AFTER_END if lift is not None and round(lift.time, 3) <= trial.end else AFTER_END
    if event.kind == "replace":
        return REPLACED
    # A peg left turned is counted by its last turn only. A peg that does not show
    # the turned face at the end is not counted by any of its turns.
    if event.site in done.turned_at:
        return TURNED_AGAIN
    return TURNED_ALREADY if event.site in done.done_before else NOT_LEFT_TURNED


def interpret(time: np.ndarray, views: dict[str, np.ndarray], skeleton: Skeleton3D, apparatus: dict, review: dict,
              two_faces: bool, stayed: list[dict], time_limit_s: float = TIME_LIMIT_S) -> TaskResult:
    """Turn the cameras' readings of the pegs into events, attempts, a trial and a score.

    ``views`` holds, per camera, what was read at every site at every instant of
    ``time`` (one of UNKNOWN, FACE_A, FACE_B, ABSENT, each camera with its own idea
    of which face is "A"). ``stayed`` says where the board was while it could be
    read, as ``_read_recording`` returns it. ``time_limit_s`` is the time after which
    the test is stopped. It stops nothing here: a trial that ran longer keeps its
    time, and the pegs turned within the limit are counted beside it
    (``pegs_turned_in_time_limit``).

    One attempt is reported as the trial (``scored_attempt``). An attempt is
    unfinished if a peg that could be read does not show the turned face at its end,
    or if none of its pegs counts as turned. It is then called "stopped early" if
    another attempt followed it, if the clinician entered an end and it is the
    reported attempt, or if at the last instant of the recording every peg that
    could be read at all shows a face. Otherwise it is called "recording ended". A
    recording without any event gives one trial with the status "not found".
    """
    sites = np.asarray(apparatus["sites"], dtype=float)
    outline = np.asarray(apparatus["display"]["outline"], dtype=float)[:-1]

    def there(points: np.ndarray, t: float) -> np.ndarray:
        """Points of the board, given at the place where it was found, moved to where the board was at time ``t``."""
        place = next((p for p in reversed(stayed) if p["from_s"] <= t), None)
        return points if place is None else pushed(points, np.array([*place["shift_m"], place["turn_rad"]]))

    state, held = agreed_states(time, views)
    # A peg's first reading shows its state at the start of the recording, unless
    # something may have been done to it by then: the board had begun to change, or a
    # hand had been at that peg. (A hand that rests on the board before the test hides
    # the pegs under it until it has turned them.)
    first_read = {site: float(time[np.argmax(state[:, site] != UNKNOWN)]) for site in range(len(sites)) if (state[:, site] != UNKNOWN).any()}
    late = sorted(set(read_late(time, state)) | {site for site, when in first_read.items() if when > time[0]
                                                  and _hand_at(skeleton, there(sites, when)[site], float(time[0]), when)[0] is not None})
    events = events_from(time, state, held, late)
    radius = apparatus["peg_top_radius_m"] or TOP_CORE * apparatus["pitch_m"]
    pegs = {id(e): there(sites, e.time)[e.site] for e in events}
    at_peg = _attach_hands(events, pegs, skeleton, radius + FINGER_M)
    events.sort(key=lambda e: e.time)

    # What every peg showed when the recording started: its first reading, or face A
    # if that reading came too late to show it. Then one tally per attempt, each
    # starting from the faces the attempt before it left.
    told = [column[column != UNKNOWN] for column in state.T]
    unread = [site for site, read in enumerate(told) if len(read) == 0]
    out_at_start = [site for site, read in enumerate(told) if len(read) and read[0] == ABSENT and site not in late]
    showing = {site: STATE_NAMES[FACE_A if site in late else int(read[read != ABSENT][0])] for site, read in enumerate(told) if (read != ABSENT).any()}
    attempts = split_attempts(events, showing)
    shown = []
    for attempt in attempts:
        shown.append(showing)
        showing = showing | {e.site: e.evidence["after"] for e in attempt if e.kind == "turn"}
    said = (review.get("trial_start_s"), review.get("trial_end_s"))
    chosen = scored_attempt(attempts, [tally(attempt, seen, len(sites), unread) for attempt, seen in zip(attempts, shown)], *said) if attempts else None

    def hand_at_work(attempt: list[Event]) -> int | None:
        """The hand that was at the pegs most often in an attempt: its index in ``skeleton.hands``."""
        visits = [at_peg[id(e)] for e in attempt if id(e) in at_peg]
        return max(set(visits), key=visits.count) if visits else None

    # The hand that did the test, taken as the patient's, is the one at the pegs most
    # often in the reported attempt. Anything another person's hand did is not part
    # of the patient's test, so a turn it made does not count. The start and the end
    # the clinician entered limit what is counted in the reported attempt.
    worker = hand_at_work(attempts[chosen]) if attempts else None

    def by_another_person(event: Event) -> bool:
        """Whether an event was made by a hand that plainly belongs to someone other than the patient (see ``made_by``).

        Three things have to hold: the hand at its peg was such a hand, the patient's hand was tracked at the moment
        of the event, and no hand that may be the patient's came within reach of the peg during the event's span.
        The nearest hand alone is not enough. A finger pointing at a peg can come nearer to its top than the fingers
        that grip it, and a patient's hand that was not tracked may have been at the peg while an examiner's hand
        steadied the board beside it.
        """
        if made_by(skeleton, at_peg.get(id(event)), worker) != ANOTHER_PERSON:
            return False
        moment = int(np.argmin(np.abs(skeleton.time - event.time)))
        if not np.isfinite(skeleton.hands[worker].xyz[moment]).all(axis=-1).any():
            return False
        inside = (skeleton.time >= event.earliest) & (skeleton.time <= event.latest)
        with np.errstate(invalid="ignore"):
            return not any((np.linalg.norm(hand.xyz[inside] - pegs[id(event)], axis=2) < HAND_REACH_M).any()
                           for index, hand in enumerate(skeleton.hands) if made_by(skeleton, index, worker) != ANOTHER_PERSON)

    others = {id(e) for e in events if by_another_person(e)}
    for event in events:
        event.evidence.pop("order", None)  # assigned again by the tallies, to the turns that count
    tallies = [tally([e for e in attempt if id(e) not in others], seen, len(sites), unread, said if n == chosen else (None, None))
               for n, (attempt, seen) in enumerate(zip(attempts, shown))]

    # One trial per attempt. The reach for an attempt's first peg is searched for
    # only after the previous attempt, whose last peg cannot have been back before
    # it was last seen out of its hole, or after the first peg was last seen
    # untouched if that was sooner. The block is taken to be where it was when
    # that first peg was lifted. An unfinished attempt counts as given up if
    # another attempt followed it, if the recording ends with every peg that could
    # be read at all in its hole and in view, or if it is the reported attempt and
    # the clinician entered an end.
    in_view_at_end = bool(len(state) and np.isin(np.delete(state[-1], unread), (FACE_A, FACE_B)).all())
    trials, onsets = [], []
    for n, (attempt, done) in enumerate(zip(attempts, tallies)):
        opening = next(e for e in attempt if e.kind == "lift")  # there is one: no peg comes back without having left
        # A peg that was neither read before it was handled nor seen out of its hole
        # has its lift timed when it was first seen back, which is too late. If that
        # was no later than when the peg with the earliest lift time was itself seen
        # out of its hole or back in it, the unread peg was lifted first, and the
        # attempt opened with it.
        earlier = [e for e in attempt if e.kind == "lift" and e.confidence == INFERRED and UNSEEN_BEFORE in e.flags and e.latest <= opening.latest]
        opening = min(earlier, key=lambda e: e.latest, default=opening)
        hand = at_peg.get(id(opening), hand_at_work(attempt))
        onset, went_on = None, False
        if hand is not None:
            after = -np.inf if n == 0 else min(attempts[n - 1][-1].earliest, opening.earliest)
            palm = np.where((skeleton.time > after)[:, None], _palm(skeleton.hands[hand]), np.nan)
            # At the board: over the block, or with a joint at the first peg. A hand that
            # works at a peg on the edge from outside is mostly beside the block.
            with np.errstate(invalid="ignore"):
                at_first_peg = (np.linalg.norm(skeleton.hands[hand].xyz - pegs[id(opening)], axis=2) < HAND_REACH_M).any(axis=1)
            at_board = over_block(skeleton.hands[hand].xyz, there(outline, opening.time)) | at_first_peg
            onset = reach_onset(skeleton.time, palm, at_board, pegs[id(opening)], opening.time, opening.earliest)
            # If the onset reaches back to the end of the previous attempt, the hand never left the board in between ...
            went_on = onset is not None and n > 0 and onset[0] <= skeleton.time[skeleton.time > after][0]
        # ... so it cannot have set off before that attempt was over: at its last return, or at its last event if it was left unfinished.
        went_on_from = (attempts[n - 1][-1].time if trials[n - 1].end is None else trials[n - 1].end) if went_on else None
        given_up = in_view_at_end or n < len(attempts) - 1 or (n == chosen and said[1] is not None)
        trials.append(_trial(done, len(sites), opening, onset, begun_before=n == 0 and bool(done.done_before or out_at_start),
                             went_on_from=went_on_from, unfinished="stopped early" if given_up else "recording ended",
                             said=said if n == chosen else (None, None)))
        onsets.append(onset)
    if attempts:
        scored, done, trial = attempts[chosen], tallies[chosen], trials[chosen]
    else:
        scored, done = [], tally([], showing, len(sites), unread)
        trial = _trial(done, len(sites), None, None, begun_before=bool(out_at_start), went_on_from=None, unfinished="not found", said=said)
    # The items of the score are the turns that left a peg turned in the reported
    # trial, with the lifts that began them. Every other event is listed but not
    # counted, and carries the reason.
    items = {id(e) for e in [*done.turned_at.values(), *done.taken_up.values()]}
    for n, attempt in enumerate(attempts):
        for event in attempt:
            if id(event) not in items:
                event.evidence["counted"] = False
                event.evidence["why_not_counted"] = _why_not_counted(event, attempt, n == chosen, done, trial, others)

    # Which hand it was: the clinician's entry if there is one, otherwise the side
    # of the hand that did the test. The clinician's entry also sets the side used
    # to read which way that hand's palm faces.
    sides = {index: hand.side for index, hand in enumerate(skeleton.hands) if hand.side in ("left", "right")}
    seen_side = sides.get(worker)
    if review.get("hand") and worker is not None:
        sides[worker] = review["hand"]
    _suggest_penalties(events, skeleton, at_peg, sides, {id(e): there(outline, e.time) for e in events})

    turned_by_another = sorted({e.site for e in scored if e.kind == "turn" and id(e) in others} - set(done.turned_at))
    # If the hand taken as the patient's may be another person's, every value of the reported attempt depends on that:
    # the time, and through it the total and the rate, and the pegs turned.
    who = who_did_the_test(skeleton, worker, set(at_peg.values()), "board")
    outcome = bears_on(_outcome(trial, done, len(sites), len(held), onsets[chosen] if attempts else None, turned_by_another), who)
    if trial.end is not None or not scored:
        ended = trial.end
    else:
        # A test that was given up ended with its last event; one that the recording
        # cut short was still going on at the last reading.
        ended = float(time[-1]) if trial.status == "recording ended" else scored[-1].time
    counts = _counts(done, len(sites), len(held), trial, outcome, review.get("penalties"), ended, time_limit_s)
    counts |= {key: bears_on(counts[key], who) for key in ("pegs_turned", "pegs_turned_in_time_limit") if key in counts}
    notes, remarks, checks = _test_notes([e for e in scored if id(e) not in others], done, out_at_start, len(attempts), chosen, counts, review,
                                         turned_by_another, time_limit_s)
    notes = _reading_notes(time, state, held, two_faces, stayed) + notes

    for event in events:
        event.time, event.earliest, event.latest = (round(v, 3) for v in (event.time, event.earliest, event.latest))
        event.evidence = {key: round(value, 3) if isinstance(value, float) else value for key, value in event.evidence.items()}
    described = dict(apparatus)
    described["turn_order"] = done.order
    described["placements"] = stayed
    described["camera_site_states"] = {serial: {str(site): run_lengths(time, own[:, site], READ_STEP_S, STATE_NAMES) for site in range(len(sites))}
                                       for serial, own in held.items()}
    return TaskResult(
        task=TASK, apparatus=described, events=events, trial=trial, outcome_label="Time to turn all pegs", outcome=outcome,
        counts=counts, working_hand=review.get("hand") or seen_side, working_hand_index=worker, notes=notes, remarks=remarks,
        checks=[check(who, ASK_WHO), *checks] if who else checks, site_states={site: run_lengths(time, state[:, site], READ_STEP_S, STATE_NAMES) for site in range(len(sites))},
        attempts=[{"start": t.start, "end": t.end, "status": t.status, "progress": t.progress, "by": made_by(skeleton, hand_at_work(attempt), worker)}
                  for t, attempt in zip(trials, attempts)],
    )


def _trial(done: Tally, n_sites: int, opening: Event | None, onset: tuple[float, float, str, float | None] | None, *, begun_before: bool,
           went_on_from: float | None, unfinished: str, said: tuple[float | None, float | None]) -> Trial:
    """Start, end and status of one attempt.

    ``opening`` is the attempt's first lift and ``onset`` the reach that led to it, as
    ``reach_onset`` gives it (None when no hand was tracked). ``begun_before`` is True
    if the board shows that the test was already under way when the recording
    started. ``went_on_from`` is when the previous attempt was over, if the hand came
    to this one straight from it. ``said`` holds the start and end the clinician
    entered for it.

    The start, unless the clinician entered one:

    * none, if ``begun_before``, if there is no ``opening``, or if there is no
      ``onset`` and the first peg could not be read before it was handled;
    * with no ``onset`` otherwise, when the first peg was last seen untouched;
    * for a hand that left a rest or turned toward the peg, the middle of the two
      instants between which it set off;
    * for a hand first tracked on its way or at the board, the beginning of its
      track, or ``went_on_from`` if that is given, kept inside the start's span.

    With an ``onset`` the start's span runs from the earlier of its two instants to
    the later one, or to the end of a pause at the board if it reports one. Without
    one it is the span of the first lift.

    The end, unless the clinician entered one, is when the last of the turned pegs
    was first seen back. There is an end only if at least one peg counts as turned
    and no peg that could be read is left showing the other face. Pegs that could
    not be read at any time do not stand in the way.

    The status is ``unfinished`` if a peg that could be read is left showing the
    other face, or if no peg counts as turned. Otherwise it is "stopped early" if a
    peg had been turned before the start the clinician entered, and "completed" if
    not. A turn that came after the end the clinician entered leaves its peg
    unturned, so that attempt gets ``unfinished``.
    """
    trial = Trial(None, None, start_rule="when the hand left its resting place for the first peg",
                  end_rule="when the last peg was first seen back in its hole, turned")
    if begun_before:
        trial.start_rule = "not in the recording: the test had already begun"
    elif opening is not None and onset is None and UNSEEN_BEFORE in opening.flags:
        trial.start_rule = "not known: the first peg could not be read before it was handled, and no hand was tracked reaching for it"
    elif opening is not None and onset is None:
        trial.start, trial.start_span = round(opening.earliest, 3), (round(opening.earliest, 3), round(opening.latest, 3))
        trial.start_rule = "when the first peg was last seen untouched; no hand was tracked reaching for it, so the reach began earlier"
    elif opening is not None:
        still, under_way, how, paused_until = onset
        trial.start, trial.start_span = round(0.5 * (still + under_way), 3), (round(still, 3), round(under_way if paused_until is None else paused_until, 3))
        if how in ("first tracked", "first tracked at the board"):
            trial.start = trial.start_span[0]
            if went_on_from is not None:
                trial.start = round(float(np.clip(went_on_from, *trial.start_span)), 3)
                trial.start_rule = "when the attempt before this one ended; the hand went straight on to the first peg"
            elif how == "first tracked":
                trial.start_rule = "when the hand was first tracked, already on its way to the first peg; the reach began a little earlier"
            else:
                trial.start_rule = "when the hand was first tracked, already at the board; the test may have begun before that"
        elif how == "turned toward the peg":
            trial.start_rule = "when the hand turned toward the first peg; it was not seen resting before that"
    if done.turned_at and not done.waiting:
        last = max(done.turned_at.values(), key=lambda e: e.time)
        trial.end, trial.end_span = round(last.time, 3), (round(last.earliest, 3), round(last.latest, 3))

    if said[0] is not None:
        trial.start, trial.start_source = float(said[0]), "clinician"
        trial.start_span, trial.start_rule = (trial.start, trial.start), "set by the clinician"
    if said[1] is not None:
        trial.end, trial.end_source = float(said[1]), "clinician"
        trial.end_span, trial.end_rule = (trial.end, trial.end), "set by the clinician"

    trial.progress = f"{len(done.turned_at)} of {n_sites} pegs turned"
    for places, what in ((done.turned_back, "turned and turned back"), (done.unread, "could not be read"),
                         (done.before_start, "turned before the start that was set"), (done.after_end, "turned after the end that was set")):
        if places:
            trial.progress += f" ({len(places)} {what})"
    # A start that the clinician set after pegs had been turned cuts off the beginning
    # of the test, just as an end set before the last peg cuts off its end.
    trial.status = unfinished if done.waiting or not done.turned_at else "stopped early" if done.before_start else "completed"
    return trial


def _counted(n: float, thing: str) -> str:
    """A number with its noun: "1 event", "3 events"."""
    return f"{n:g} {thing}" + ("" if n == 1 else "s")


def _places(sites: list[int]) -> str:
    """Peg places as a clinician reads them, counted from 1: "place 3, 8"."""
    return "place " + ", ".join(str(site_number(site)) for site in sites)


def _doubts(done: Tally) -> list[tuple[str, str]]:
    """How pegs that could not be read properly limit a result that depends on the
    whole board having been turned: each best possible status, with its reason."""
    doubts = []
    assumed = sorted(site for site, turn in done.turned_at.items() if UNSEEN_BEFORE in turn.flags)
    if assumed:
        doubts.append((ESTIMATED, "Could not be read before it was handled, and counted as turned on the assumption that it began with the same "
                                  f"face up as the others: {_places(assumed)}."))
    if done.unread:
        doubts.append((UNRELIABLE, f"Could not be read at any time, so it is not known whether its peg was turned: {_places(done.unread)}."))
    return doubts


def _trusted(value: float, unit: str, doubts: list[tuple[str, str]]) -> Value:
    """A value with the status its doubts allow. Each doubt is a status with its reason.

    The app shows an unreliable value with only its first reason, so the reasons are
    ordered worst first. That only one camera saw the board is a reason only if
    nothing else keeps the value from being measured, because the quality panel
    already reports it for the whole recording.
    """
    if any(reason != ONE_CAMERA for _, reason in doubts):
        doubts = [doubt for doubt in doubts if doubt[1] != ONE_CAMERA]
    doubts = sorted(doubts, key=lambda doubt: STATUS_ORDER.index(doubt[0]), reverse=True)
    return Value(value, unit, worst(MEASURED, *(status for status, _ in doubts)), list(dict.fromkeys(reason for _, reason in doubts)))


def _outcome(trial: Trial, done: Tally, n_sites: int, n_cameras: int, onset: tuple[float, float, str, float | None] | None,
             turned_by_another: list[int]) -> Value:
    """The score with how far it can be trusted and why. ``onset`` is the reach that
    led to the trial's first lift, as ``reach_onset`` gives it, and
    ``turned_by_another`` lists the sites another person's hand turned that are not
    counted as turned (see ``_test_notes``, whose note names them).

    There is no score, in this order of checking: if no event was found; if both
    start and end are known and the end is not after the start; if a peg was turned
    before the start or after the end the clinician entered; if a peg that could be
    read is left showing the other face, or no peg counts as turned; if the start is
    not known.

    Otherwise the score is the end minus the start. It is an estimate when:

    * the clinician did not enter the start. A wait is reported with it in two
      cases. If ``onset`` reports a pause at the board on the way to the first peg,
      the pause is reported whatever its length. If the hand was first tracked at
      the board, the time from the start to the end of the start's span is reported
      when it is more than ``STOPWATCH_S``;
    * the clinician did not enter the end, and the last peg's return was hidden for
      more than ``STOPWATCH_S``, or was not confirmed by two cameras;
    * a turned peg could not be read before it was handled (``_doubts``).

    It is unreliable when a peg could not be read at any time (``_doubts``)."""
    if trial.status == "not found":
        return Value.missing("s", "No peg was seen being lifted or turned.")
    if trial.start is not None and trial.end is not None and trial.end <= trial.start:
        return Value.missing("s", "The end of the test lies before its start.")
    if done.before_start or done.after_end:
        window = {(True, False): "after the start", (False, True): "by the end", (True, True): "between the start and the end"}[
            (trial.start_source == "clinician", trial.end_source == "clinician")]
        turned = f"Only {len(done.turned_at)} of {n_sites} pegs were" if done.turned_at else "No peg was"
        reasons = [f"{turned} turned {window} that the clinician set, so there is no time for the whole board."]
        reasons += [f"Turned {when}: {_places(places)}." for places, when in ((done.before_start, "before the start"),
                                                                             (done.after_end, "after the end")) if places]
        return Value(None, "s", UNAVAILABLE, reasons)
    if done.waiting or not done.turned_at:
        if turned_by_another:
            return Value.missing("s", f"Only {len(done.turned_at)} of {n_sites} pegs were turned by the hand that did the test, so there is no time "
                                      "for the whole board.")
        return Value.missing("s", f"Only {len(done.turned_at)} of {n_sites} pegs were seen turned, so there is no time for the whole board.")
    if trial.start is None:
        return Value.missing("s", f"The start of the test is {trial.start_rule}.")
    doubts = []
    if trial.start_source != "clinician":
        doubts.append((ESTIMATED, f"The start is taken as {trial.start_rule}. The spoken start signal is not in the recording."))
        # A hand that stayed at the board before it took the first peg may have been
        # waiting for the signal there. A pause on the way to the peg is always
        # reported. The stay of a hand first tracked at the board is reported only
        # if it is longer than a stopwatch would show (``STOPWATCH_S``).
        _, _, how, paused_until = onset or (None, None, None, None)
        waited = trial.start_span[1] - trial.start
        if paused_until is not None:
            doubts.append((ESTIMATED, f"On its way to the first peg the hand paused over the board until {paused_until:.1f} s. If the test was "
                                      f"started only then, the time is {paused_until - trial.start:.1f} s shorter."))
        elif how == "first tracked at the board" and waited > STOPWATCH_S:
            doubts.append((ESTIMATED, f"The hand then stayed at the board for {waited:.1f} s before it lifted the first peg. If it waited there "
                                      "for the start signal, the time is up to that much shorter."))
    if trial.end_source != "clinician":
        last = max(done.turned_at.values(), key=lambda e: e.time)
        hidden = last.latest - last.earliest
        if hidden > STOPWATCH_S:
            doubts.append((ESTIMATED, f"The last peg was hidden for {hidden:.1f} s while it was put back; the test may have ended up to that much "
                                      "earlier."))
        if last.confidence != CONFIRMED:
            doubts.append((ESTIMATED, "Only one camera saw the last peg turned." if n_cameras > 1 else ONE_CAMERA))
    return _trusted(round(trial.end - trial.start, 2), "s", doubts + _doubts(done))


def _counts(done: Tally, n_sites: int, n_cameras: int, trial: Trial, outcome: Value, penalties: dict | None, ended: float | None,
            time_limit_s: float) -> dict[str, Value]:
    """Pegs turned, the clinician's penalties, the total with them and the rate.

    ``penalties`` holds how often the clinician saw each kind of penalty, or is None
    while nothing has been entered; ``ended`` is when the attempt was over, whether or
    not it was finished. If the attempt lasted more than ``time_limit_s`` from its
    start, ``pegs_turned_in_time_limit`` counts the pegs turned by then.
    """
    seen_once = sum(1 for e in done.turned_at.values() if e.confidence != CONFIRMED)
    if n_cameras < 2:
        by_cameras = [(ESTIMATED, ONE_CAMERA)]
    elif seen_once:
        by_cameras = [(ESTIMATED, f"{seen_once} of the turned pegs {'was' if seen_once == 1 else 'were'} seen turned by one camera only.")]
    else:
        by_cameras = []
    turned = _trusted(float(len(done.turned_at)), "pegs", by_cameras + _doubts(done))
    counts = {"pegs_turned": turned, "peg_places": Value(float(n_sites), "pegs")}
    if trial.start is not None and ended is not None and ended - trial.start > time_limit_s:
        in_time = sum(1 for e in done.turned_at.values() if e.time <= trial.start + time_limit_s)
        counts["pegs_turned_in_time_limit"] = Value(float(in_time), "pegs", turned.status, list(turned.reasons))

    # Penalties count once the clinician has entered them, zeros included. Until
    # then the total is the time alone, and says so.
    seen = {kind: float(penalties.get(kind) or 0) for kind in PENALTY_S} if penalties is not None else {}
    for kind, times in seen.items():
        counts[f"penalty_{kind}"] = Value(times, "times")
    if outcome.value is None:
        total = Value.missing("s", "There is no time to add penalties to.")
    elif penalties is None:
        total = _trusted(outcome.value, "s", [(outcome.status, reason) for reason in outcome.reasons]
                         + [(ESTIMATED, "No penalties have been entered; this is the time without any.")])
    else:
        added = sum(PENALTY_S[kind] * times for kind, times in seen.items())
        total = Value(round(outcome.value + added, 2), "s", outcome.status, list(outcome.reasons))
    counts["total_with_penalties_s"] = total
    # For children the result is read as a rate: pegs turned per second of that
    # total. It is as doubtful as the more doubtful of the two numbers, and a reason
    # they share is given once.
    if total.value is None:
        counts["pegs_per_second"] = Value(None, "pegs/s", total.status, outcome.reasons)
    else:
        counts["pegs_per_second"] = _trusted(round(len(done.turned_at) / total.value, 3), "pegs/s",
                                             [(total.status, reason) for reason in total.reasons] + [(turned.status, reason) for reason in turned.reasons])
    return counts


def _reading_notes(time: np.ndarray, state: np.ndarray, held: dict[str, np.ndarray], two_faces: bool, stayed: list[dict]) -> list[str]:
    """What the clinician should know about how well the board could be read, in plain sentences."""
    notes: list[str] = []
    n_sites = state.shape[1]
    if n_sites != PROTOCOL_PEGS:
        notes.append(f"The board found has {n_sites} peg places; the standard test has {PROTOCOL_PEGS}.")
    if not two_faces:
        notes.append("The pegs showed only one face color in this recording, so a turned peg could not be told from an unturned one.")
    for before, after in zip(stayed[:-1], stayed[1:]):
        shift_mm = 1000.0 * np.hypot(*np.subtract(after["shift_m"], before["shift_m"]))
        turn_deg = abs(np.degrees(after["turn_rad"] - before["turn_rad"]))
        if shift_mm >= 1000.0 * MOVE_NOTICED_M or turn_deg >= MOVE_NOTICED_DEG:
            notes.append(f"The board was pushed at about {after['from_s']:.1f} s, by about {shift_mm:.0f} mm"
                         + (f" and {turn_deg:.0f} degrees of turn" if turn_deg >= MOVE_NOTICED_DEG else "")
                         + ". The pegs were followed to their new place; readings while the board moved are missing.")
    recorded_s = float(time[-1] + READ_STEP_S - time[0]) if len(time) else 0.0
    lost_s = recorded_s - sum(p["to_s"] - p["from_s"] for p in stayed)
    if lost_s >= WORTH_TELLING_S:
        notes.append(f"For about {lost_s:.0f} s in all the board could not be made out where it had stood or been pushed to; no peg was read then.")
    never = [site for site in range(n_sites) if not (state[:, site] != UNKNOWN).any()]
    if never and lost_s < recorded_s:
        notes.append(f"No camera had a clear view at any time of peg {_places(never)}.")
    first, *others = held.values()
    disagreed = sum(float(((first != UNKNOWN) & (other != UNKNOWN) & (other != first)).sum()) for other in others) * READ_STEP_S
    if disagreed >= WORTH_TELLING_S:
        notes.append(f"The two cameras read a peg differently for {disagreed:.0f} s in total; those moments are shown as 'cannot tell'.")
    return notes


def _test_notes(scored: list[Event], done: Tally, out_at_start: list[int], n_attempts: int, chosen: int | None, counts: dict[str, Value],
                review: dict, turned_by_another: list[int], time_limit_s: float) -> tuple[list[str], list[str], list[str]]:
    """What the clinician should know about how the test went, in plain sentences.

    Returns the notes (what can change the score), the remarks (what cannot) and
    the checks (what to look at in the video). ``scored`` holds the events of the
    reported attempt that were not made by another person's hand.
    ``turned_by_another`` lists the sites at which such a hand turned a peg in that
    attempt and the peg is not counted as turned.
    """
    notes: list[str] = []
    remarks: list[str] = []
    checks: list[str] = []
    # Pegs turned before a start the clinician set are reported with the score, which then has no time.
    turned = [site for site in done.done_before if site not in out_at_start + done.before_start]
    if turned or out_at_start:
        found = [text for text, places in ((f"already turned at the start: {_places(turned)}", turned),
                                           (f"already out of its hole at the start: {_places(out_at_start)}", out_at_start)) if places]
        notes.append("The test seems to have begun before the recording: " + "; ".join(found) + ".")
    if n_attempts > 1:
        remarks.append(f"The recording holds {n_attempts} attempts at the test; attempt {chosen + 1} is the one reported.")
    if turned_by_another:
        notes.append(f"Turned by another person's hand, plainly larger or smaller than the hand that did the test, and so not counted as turned: "
                     f"{_places(turned_by_another)}.")
    if done.turned_back:
        notes.append(f"Turned and then turned back, and so not counted as turned: {_places(done.turned_back)}.")
    elif done.turns > len(done.turned_at):
        remarks.append("Some pegs were turned more than once in this attempt.")
    # The side is the tracker's label for a hand, and it sometimes mislabels a hand.
    # The note states what was recognized and leaves the conclusion to the clinician.
    hands = [e.hand for e in scored if e.hand]
    if len(set(hands)) > 1:
        checks.append(check(f"The hand at the pegs was recognized as the left one at {_counted(hands.count('left'), 'event')} and as the right "
                            f"one at {_counted(hands.count('right'), 'event')}.", "Please check whether both hands were used."))
    if "pegs_turned_in_time_limit" in counts:
        remarks.append(f"The test ran past {time_limit_s:g} s, where it is stopped by rule; "
                       f"{_counted(counts['pegs_turned_in_time_limit'].value, 'peg')} had been turned by then.")
    if float((review.get("penalties") or {}).get("drop") or 0) > 0:
        notes.append("The stopwatch is paused while a dropped peg is fetched. That pause is not taken out of the time shown here.")
    return notes, remarks, checks
