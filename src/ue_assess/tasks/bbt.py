"""Box and Blocks Test: find the box and its partition, then count the carries over it.

The apparatus is a box with two compartments separated by a partition that is
higher than the walls. One compartment starts full of small blocks. The patient
carries them over the partition one at a time for a minute, and the score is the
number of carries in which the fingertips went over the partition.

``locate`` finds the box in the depth data: walls of one height around a rectangle,
with a straight, taller ridge across it. The box's size, the heights of the walls
and the partition, and the partition's position are all measured. The dimensions of
the standard box are used only as loose limits on what can be a box at all. The
compartment that holds more blocks at the start is the source.

``analyze`` follows two independent things:

* the hand: its tracked fingertips go down to the blocks in the source compartment,
  then cross the measured partition plane to above the target compartment. That is
  one trip until the fingertips are down at the blocks again, however many times
  the hand hovers or trembles back and forth across the partition on the way;
* the box: what is in each compartment, read from depth whenever nothing is
  reaching into it, and what is above each opening. A block that has arrived shows
  as a patch of the target compartment that got higher. A block that was taken shows
  as a patch of the source heap that got lower.

A crossing of the hand is a carry if the box supports it: a block arrived with it,
or something was above the opening of the target compartment while the fingertips
were tracked there, or that opening could not be seen. The carry is "confirmed"
when a block was seen to arrive, or when the target compartment could not be read
and a block was seen taken from the heap. Otherwise it is "single", because blocks
do land where no camera sees them.

A block that arrives while the tracked fingertips stay on the source side was
tossed. It is reported and not counted. A block that arrives while the hand is not
tracked is counted if an arm was seen reaching into the target compartment, or if
that compartment was out of sight at the time. It is not counted if the compartment
was in plain view and nothing reached in. Such a carry is marked, so that the
clinician sees how much of the score depends on it.

Nothing is read from what the cameras did not show. If frames were lost and no
camera has a picture of the box at some instant, that instant says nothing about
either compartment, and a compartment that is out of sight is neither free nor
reached into. The score reports how much of the test went unobserved. Its status is
lowered according to how many carries would have fit into that time at the
patient's own pace.

The hand tracker can report one hand as several, when it lost the hand and found it
again. Its hands are therefore merged unless something shows they are two. The hand
that made the most carries in the timed part did the test (in the whole recording,
while the timed part is not yet known). A carry made by another hand is listed and
not counted. If two cameras measured the hands as plainly different in size, the
carry is reported as another person's. If the hand that did the test is the larger
one and a smaller hand also made carries, the clinician is asked who did the test
(``tasks.who_did_the_test``).
While the hand that did the test is not tracked, an arm that the box shows over the
blocks is taken as that hand being back at the blocks.

No start signal is recorded. The test is taken to begin with the reach that fetched
the first block, and to last as long as the clinic's rules say. Carries made before
the target compartment was last emptied belong to an earlier attempt, a
demonstration or a practice run. They are listed, and the last attempt is scored.
A carry before the start or after the end of the timed part is listed with
``evidence["counted"]`` False, as is every other event that is not an item of the
score, and ``evidence["why_not_counted"]`` gives the reason.

The walls are checked at every reading, because boxes get pushed during a test.
When they have moved, the box is located again, and from then on the partition and
compartments are taken at its new position.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field, fields, replace

import cv2
import numpy as np

from ue_assess.model import CONFIRMED, ESTIMATED, INFERRED, MEASURED, SINGLE, STATUS_ORDER, UNAVAILABLE, UNRELIABLE, Event, TaskResult, Trial, Value, worst
from ue_assess.numeric import missing_is_fine
from ue_assess.pose.fuse import MISSING, Hand3D, Skeleton3D
from ue_assess.pose.hand_models import FINGERTIPS, PALM
from ue_assess.tasks import (AFTER_END, ANOTHER_PERSON, ASK_WHO, BEFORE_START, BY_ANOTHER_PERSON, bears_on, check, different_people, made_by,
                             who_did_the_test)
from ue_assess.tasks.scene import Region, TableScene

TASK = "BBT"

# -- The test as written in the instruction sheet ----------------------------------

# "The score is the number of blocks carried from one compartment to the other in one
# minute", timed from the examiner's word "Go".
TEST_S = 60.0

# -- Mapping the table -------------------------------------------------------------

# Cell size of the height maps. A block face (about 25 mm) covers some forty cells
# and a wall top (12 to 15 mm) three or four, while a cell still holds several depth
# pixels at the working distance of 0.6 to 0.8 m.
CELL_M = 0.004
# Number of instants, spread over the recording, at which the table is mapped to find
# the box. Each costs one depth image per camera.
LOOKS = 24
# The fixed scene is the height each cell is at or below in this share of the looks
# (a low percentile). An arm reaching over the box raises a cell only while it is
# there, so a low share removes it. The minimum itself would let through the
# occasional depth pixel that reads too low at an edge.
STILL_SHARE = 0.2
# A cell hidden from every camera is still "seen" whenever an arm passes above it,
# and would get the height of the arm. Only cells seen in at least this share of the
# looks are treated as showing something fixed.
STILL_SEEN_SHARE = 0.5

# -- Finding the box ---------------------------------------------------------------

# A wall rises at least this far above something within a wall's thickness of it.
# This is more than one block (25 mm), so that blocks lying in the box are not
# mistaken for walls, and less than half the wall height of the demo box (88 mm).
WALL_STEP_M = 0.04
# How far to look for the lower ground beside a wall: the thickness of a wall, which
# is 12 to 15 mm on the demo box.
WALL_REACH_M = 0.012
# The tops of the four walls lie at one height. On the demo box, 96 % of the cells
# along the rim read within 14 mm of it (depth noise, the two cameras' calibration,
# and depth pixels that mix the wall top with what lies beside it).
RIM_TOLERANCE_M = 0.015
# Loose limits on what can be a box at all: the sides of the outer rectangle and the
# height of the walls. The standard box is 537 x 254 x 85 mm, but clinics use other
# makes.
SIDE_RANGE_M = (0.15, 0.80)
WALL_HEIGHT_RANGE_M = (0.04, 0.20)
# A straight run of wall has to be at least this long to be considered as a side.
MIN_SIDE_RUN_M = 0.08
# Two rectangles are covered by wall top "about equally" when the covered shares of
# their outlines differ by at most this: 3 % of the outline of a box is some 5 cm of
# wall, about what an arm hides.
OUTLINE_TIE = 0.03
# At most this many candidate lines are kept per direction, strongest first. A box
# has two per direction; the rest allows for other straight things on the table.
MAX_LINES = 12
# Wall tops of up to this many different heights are tried as the rim of the box.
MAX_RIM_HEIGHTS = 3
# Cells this close to the line of a wall count as that wall's top when its position
# is measured: twice the thickness of a wall.
WALL_BAND_M = 2 * WALL_REACH_M
# The partition is higher than the walls by more than a block lying on a wall top
# would be.
PARTITION_ABOVE_WALL_M = 0.03
# Cells within this distance of the fitted line belong to the partition. Each camera
# sees the face turned toward it, 6 mm apart on the demo box, and the cells along
# the board spread over 17 mm.
PARTITION_BAND_M = 0.012
# The partition has to be seen along at least this share of the box's width, and each
# compartment has to take up at least this share of its length.
MIN_PARTITION_COVER = 0.5
MIN_COMPARTMENT_SHARE = 0.3
# The floor of a box is a board lying on the table. Where blocks cover it and no
# camera sees it bare, it is assumed to be no higher than this (13 mm in the demo box).
MAX_FLOOR_M = 0.02
# When the cameras can see into only one compartment, it is the source if the blocks
# in it are this deep on average: half a block. The 150 blocks of the standard test
# are 40 mm deep in the demo box; its empty compartment reads 5 mm.
MIN_HEAP_M = 0.0125

# -- Watching the box --------------------------------------------------------------

# Time between two looks at the box. A block is at rest in the target compartment for
# as long as the hand is away fetching the next one: 0.47 s or more in the demo
# recording, at 48 blocks a minute. Three looks have to fit into that, even for
# someone twice as fast. A camera contributes to a look if it took a depth image
# within this time of it. A gap of up to twice this time between two of a camera's
# depth images is bridged that way; a longer gap is not.
READ_STEP_S = 1.0 / 15.0
# Table mapped around the box while watching it: the walls and the band beside them.
WATCH_MARGIN_M = 2 * WALL_BAND_M
# A half wall is in view when its top is found along at least this share of its
# length. Another wall crossing that position would show less than that.
WALL_SEEN_SHARE = 0.25
# A half wall is out of place when it is found this far from its usual position. In
# the demo recording, in which the box did not move, a half wall was found at most
# 7 mm from its usual position in single looks, and less than 5 mm in 98 % of them.
# (A hand lying on a wall can shift where that half wall is found by more than
# this, which is why one half wall alone does not count as a move.)
MOVE_TOLERANCE_M = 0.008
# After the box was moved, it is searched for again in stretches of this length,
# mapped at this many instants each. The box may not be found in a stretch, or not
# found at rest where the stretch showed it because it was still moving for part of
# the time. The next stretch then begins this much later.
RELOCATE_S = 2.0
RELOCATE_LOOKS = 8
RELOCATE_STEP_S = 0.5
# Blocks are read inside the walls and partition by this margin: next to a wall the
# depth pixels mix wall and floor.
CONTENT_INSET_M = 0.02
# A compartment can be read when at least this share of its floor area is in view.
# With less, a block is more likely to land out of sight than in sight.
MIN_SEEN_SHARE = 0.5
# Something is reaching into a compartment when it is this much higher than the
# walls over the opening. One more block on a heap (25 mm) stays below it; a hand or
# forearm above the opening does not.
REACH_ABOVE_M = 0.03
# ... over at least this area. In the demo recording, what showed above an opening
# while no arm reached in (stray depth pixels beside the moving arm) never covered
# more than 2.7 cm2.
MIN_REACH_M2 = 3.0e-4
# Whatever reaches in is an arm, not a block in flight, when it covers this much of
# the opening. A block covers 11 cm2 at most, seen corner on. The smallest reach in
# the demo recording, by an adult, covered 63 cm2, and the hand and wrist of a small
# child would cover about half of that.
MIN_ARM_M2 = 2.0e-3
# A reading of a compartment is the median of this many looks in a row: the smallest
# number whose median rejects a depth value that is wrong in one look.
SETTLED_LOOKS = 3
# A cell has changed when its height differs by this much: a third of a block, and
# three times what 95 % of the cells at rest differ by between two readings (2.6 mm
# in the demo recording).
MIN_CHANGE_M = 0.008
# A block that arrived or left shows as a patch of changed cells of at least this
# area: a third of a block face. In the demo recording the smallest patch left by a
# block that was seen arriving measured 3.8 cm2, and patches between two readings
# with nothing happening in between stayed below 2 cm2.
MIN_PATCH_M2 = 2.0e-4
# The largest area one block can show from above: balanced on a corner, 1.7 times
# the face of a 25 mm block. A larger area in a compartment is more than one block.
ONE_BLOCK_M2 = 1.1e-3
# A block that was let go comes to rest within this time. In the demo recording the
# last one lay still 0.33 s after the hand had left the compartment.
SETTLING_S = 0.5

# -- Following the hand -------------------------------------------------------------

# The fingertips count as over a compartment when they are this far past the
# partition plane. It covers the uncertainty of a tracked fingertip (12 mm in the
# demo recording) and of the plane itself (5 mm, plus half the board's thickness).
SIDE_MARGIN_M = 0.02
# A joint whose estimated error is larger than this cannot show which side of the
# partition it is on and is left out: one fingertip position in a thousand in the
# demo recording.
MAX_JOINT_ERROR_MM = 30.0
# The fingertips are "over" a compartment when they are inside the lines of the
# walls by at least this much: half a wall, so that a hand lying against the outside
# of a wall does not count.
WALL_HALF_M = 0.01
# A hand has set off once it is REACH_SLACK_M from where it rested, and counts as
# still resting within REACH_NOISE_M, the tracking noise: the palm of the resting
# hand in the demo recording was found up to 9 mm from its position.
REACH_SLACK_M = 0.02
REACH_NOISE_M = 0.01
# A hand that has stayed in one place for this long is resting there, not passing
# through: a hand that still covers its last 2 cm in a second is not resting.
REST_S = 1.0
# The speed of a hand is computed over this long. The noise of a resting palm
# (REACH_NOISE_M) then reads as 5 cm/s. The quickest reach in the demo recording,
# from rest to the blocks, took 0.3 s, which is still longer than this.
SPEED_OVER_S = 0.2
# The onset of a reach is found by going back in time from its fastest instant to
# the last instant at which the palm's speed was below this share of the peak speed.
# This is the usual criterion for the onset of a reaching movement in movement
# analysis (5 to 10 % of the peak). The instant the hand left its resting place is
# not used where the speed gives an onset: a hand often shifts some time before it
# reaches, and that instant would put the start too early.
ONSET_SHARE = 0.1
# The share of an interval during which the fingertips must be tracked for the track
# to show what the hand did in it.
TRACKED_SHARE = 0.8
# Two tracks are two hands, and not two pieces of one, when both were followed at once
# for longer than this. Where the tracker loses a hand and finds it again, the old
# track and the new one overlap only briefly. A second hand resting beside the
# working one is followed along with it for seconds at a stretch.
SLIP_S = 1.0
# Time without a hand track or without frames that is reported to the clinician. A
# shorter gap hides at most one carry, even at the pace of the adult in the demo
# recording (one crossing every 1.2 s).
WORTH_SAYING_S = 1.0

SOURCE, TARGET = -1, 1
SITE = {SOURCE: 0, TARGET: 1}
FREE, REACHED_INTO, UNKNOWN = "free", "reached into", "cannot tell"

# Why a block that came over is not counted (``evidence["why_not_counted"]``).
NO_CROSSING = "fingertips did not cross"
OTHER_HAND = "made by another hand"
NOTHING_REACHED_IN = "nothing reached into the compartment, which was in plain view"
# The remark on a block that arrived with no crossing of the hand seen, counted or not.
NOT_SEEN_CROSSING = "no crossing of the hand was seen"
# How having only one camera affects the count.
ONE_CAMERA = "Only one camera saw the table, so the place of the fingertips at the partition is less exact."


# ---------------------------------------------------------------------------
# The box
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Box:
    """The box as measured, in the world frame (meters).

    The box has its own frame: ``u`` runs along its length from the source end to the
    target end, ``v`` across it, both from the middle of the outer rectangle. The
    partition is the line ``u = partition_u + partition_slope * v``. It is fitted
    separately, because the board sits loose in its slots and need not be square to
    the walls.
    """

    center: tuple[float, float]
    angle: float  # direction of +u, radians
    length: float  # between the middles of the two end walls
    width: float  # between the middles of the two long walls
    wall_m: float  # height of the wall tops above the table
    floor_m: float  # height of the compartment floors above the table
    partition_u: float
    partition_slope: float
    partition_span: tuple[float, float]  # extent of the board along v
    partition_top_m: float

    def frame(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points (..., 2 or 3) in the box frame: ``(u, v)``."""
        rel = np.asarray(xy, dtype=float)[..., :2] - np.asarray(self.center)
        c, s = np.cos(self.angle), np.sin(self.angle)
        return rel[..., 0] * c + rel[..., 1] * s, rel[..., 1] * c - rel[..., 0] * s

    def world(self, u, v) -> np.ndarray:
        """Box-frame coordinates back to world (x, y)."""
        u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
        c, s = np.cos(self.angle), np.sin(self.angle)
        return np.stack([self.center[0] + u * c - v * s, self.center[1] + u * s + v * c], axis=-1)

    def across(self, xy: np.ndarray) -> np.ndarray:
        """Distance from the partition plane, positive on the target side."""
        u, v = self.frame(xy)
        return (u - self.partition_u - self.partition_slope * v) / np.hypot(1.0, self.partition_slope)

    def over(self, xy: np.ndarray, side: int, inset_m: float) -> np.ndarray:
        """True where points lie over one compartment, ``inset_m`` inside its walls and partition."""
        u, v = self.frame(xy)
        with missing_is_fine():
            return (np.abs(v) <= self.width / 2 - inset_m) & (side * u <= self.length / 2 - inset_m) & (side * self.across(xy) >= inset_m)

    def corners(self) -> np.ndarray:
        """The four corners of the outer rectangle, world (x, y), in order around it."""
        half_l, half_w = self.length / 2, self.width / 2
        return self.world([-half_l, half_l, half_l, -half_l], [-half_w, -half_w, half_w, half_w])

    def compartment_center(self, side: int) -> np.ndarray:
        return self.world((self.partition_u + side * self.length / 2) / 2, 0.0)

    def turned(self) -> "Box":
        """The same box described from the other end (source and target swapped)."""
        return replace(self, angle=float(self.angle + np.pi), partition_u=-self.partition_u,
                       partition_span=(-self.partition_span[1], -self.partition_span[0]))

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Box":
        return cls(center=tuple(d["center"]), angle=d["angle"], length=d["length"], width=d["width"], wall_m=d["wall_m"],
                   floor_m=d["floor_m"], partition_u=d["partition_u"], partition_slope=d["partition_slope"],
                   partition_span=tuple(d["partition_span"]), partition_top_m=d["partition_top_m"])


def displacement(new: Box, old: Box) -> float:
    """How far a newly measured box lies from an earlier one, in meters.

    The comparison uses the two quantities that are measured best and that the
    analysis depends on: the position of the partition, and the position of the box
    along the partition (from the two long walls).
    """
    return float(np.hypot(old.across(new.world(new.partition_u, 0.0)), old.frame(np.asarray(new.center))[1]))


# ---------------------------------------------------------------------------
# Finding the box in a map of the fixed scene
# ---------------------------------------------------------------------------


def still_heights(maps: np.ndarray) -> np.ndarray:
    """The fixed scene in a stack of height maps (looks, rows, cols); NaN where it cannot be determined.

    For each cell, the height it is at or below in ``STILL_SHARE`` of the looks that saw it.
    """
    ordered = np.sort(maps, axis=0)  # looks that did not see a cell sort to the end
    seen = np.isfinite(maps).sum(axis=0)
    rank = np.clip(np.ceil(STILL_SHARE * seen).astype(int) - 1, 0, len(maps) - 1)
    still = np.take_along_axis(ordered, rank[None], axis=0)[0]
    return np.where(seen >= STILL_SEEN_SHARE * len(maps), still, np.nan)


def wall_tops(height: np.ndarray, cell_m: float) -> np.ndarray:
    """Cells that are the top of something wall-like.

    Such a cell is at least ``WALL_STEP_M`` above the lowest ground within a wall's
    thickness of it, and nothing within that distance is clearly higher. The second condition
    excludes the flanks of taller things: the foot of the partition, the edge of an
    arm. ``height`` holds 0 where nothing was seen.
    """
    reach = max(1, int(round(WALL_REACH_M / cell_m)))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reach + 1, 2 * reach + 1))
    return (height - cv2.erode(height, kernel) >= WALL_STEP_M) & (cv2.dilate(height, kernel) - height <= RIM_TOLERANCE_M)


def _rim_cells(height: np.ndarray, wall_m: float, cell_m: float) -> np.ndarray:
    """Cells that are the top of a wall of the given height."""
    return wall_tops(height, cell_m) & (np.abs(height - wall_m) <= RIM_TOLERANCE_M)


def _peaks(counts: np.ndarray, min_count: float, at_most: int) -> np.ndarray:
    """Indices where ``counts`` has a local maximum of at least ``min_count``. At most ``at_most`` are returned, strongest first."""
    padded = np.concatenate([[0.0], counts, [0.0]])
    peaks = np.nonzero((padded[1:-1] >= min_count) & (padded[1:-1] >= padded[:-2]) & (padded[1:-1] > padded[2:]))[0]
    return peaks[np.argsort(-counts[peaks], kind="stable")][:at_most]


def _counts_along(values: np.ndarray) -> tuple[float, np.ndarray]:
    """How many cells lie at each position along one direction, lightly smoothed.

    Returns the position of the first bin and the counts. Summing each bin with its
    neighbors evens out the uneven way a slanted line falls into bins.
    """
    first = np.floor(values.min())
    counts = np.bincount((values - first).astype(int)).astype(float)
    return first, np.convolve(counts, np.ones(3), mode="same")


def line_direction(cells: np.ndarray) -> float:
    """The angle (0 to 90 degrees, in radians) at which the cells best line up along two perpendicular directions."""
    best_score, best_angle = -1.0, 0.0
    for angle in np.radians(np.arange(0.0, 90.0, 0.5)):
        a = np.array([np.cos(angle), np.sin(angle)])
        b = np.array([-a[1], a[0]])
        score = sum(float((_counts_along(cells @ axis)[1] ** 2).sum()) for axis in (a, b))
        if score > best_score:
            best_score, best_angle = score, float(angle)
    return best_angle


def line_positions(values: np.ndarray, min_count: float) -> np.ndarray:
    """Positions along one direction at which at least ``min_count`` cells line up (counted over three neighboring
    bins), in ascending order. At most ``MAX_LINES`` are returned, the strongest."""
    first, counts = _counts_along(values)
    return np.sort(_peaks(counts, min_count, MAX_LINES)) + first + 0.5


@dataclass(frozen=True)
class Rim:
    """A rectangle of wall tops in a height map. Positions and sizes are in cells."""

    center: np.ndarray  # (col, row)
    angle: float  # direction of the long sides, radians
    length: float
    width: float
    wall_m: float  # height of the wall tops

    def axes(self) -> tuple[np.ndarray, np.ndarray]:
        """Unit vectors along the long and the short sides, as (col, row)."""
        a = np.array([np.cos(self.angle), np.sin(self.angle)])
        return a, np.array([-a[1], a[0]])

    def corners(self) -> np.ndarray:
        a, b = self.axes()
        return np.array([self.center + su * self.length / 2 * a + sv * self.width / 2 * b for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1))])


def _outline(corners: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Cells (rows, cols) along each of the four sides of a rectangle given as (col, row) corners."""
    sides = []
    for k in range(4):
        p, q = corners[k], corners[(k + 1) % 4]
        steps = np.linspace(0.0, 1.0, int(np.hypot(*(q - p))) + 2)[:, None]
        col, row = np.round(p + (q - p) * steps).astype(int).T
        sides.append((row, col))
    return sides


def rim_support(on_rim: np.ndarray, corners: np.ndarray) -> np.ndarray:
    """Per side of a rectangle, the share of its length that lies on cells of ``on_rim``."""
    support = np.zeros(4)
    for k, (row, col) in enumerate(_outline(corners)):
        inside = (col >= 0) & (col < on_rim.shape[1]) & (row >= 0) & (row < on_rim.shape[0])
        support[k] = on_rim[row[inside], col[inside]].sum() / len(row)
    return support


def _spans(lines: np.ndarray, shortest: float, longest: float) -> list[tuple[float, float]]:
    """Pairs of parallel lines that could be two opposite sides of a box."""
    return [(lo, hi) for i, lo in enumerate(lines) for hi in lines[i + 1:] if shortest <= hi - lo <= longest]


def find_rim(height: np.ndarray, cell_m: float) -> Rim | None:
    """The rectangle whose four sides are wall tops of one height; None when the map holds no walls.

    ``height`` is a height map with unseen cells set to 0.
    """
    tops = wall_tops(height, cell_m)
    # Heights that many wall tops share are candidates for the height of the rim.
    step = RIM_TOLERANCE_M / 3
    bins = np.arange(WALL_HEIGHT_RANGE_M[0], WALL_HEIGHT_RANGE_M[1] + step, step)
    shared = np.convolve(np.histogram(height[tops], bins)[0], np.ones(3), mode="same")
    shortest, longest = SIDE_RANGE_M[0] / cell_m, SIDE_RANGE_M[1] / cell_m
    found = []  # (share of the outline on wall top, height of that wall top, rim)
    for i in _peaks(shared, 2 * shortest, MAX_RIM_HEIGHTS):
        wall_m = float(bins[i] + step / 2)
        rim = tops & (np.abs(height - wall_m) <= RIM_TOLERANCE_M)
        rows, cols = np.nonzero(rim)
        # A side can lie one cell away from the wall top it was found from.
        near_rim = cv2.dilate(rim.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        top_height = cv2.dilate(np.where(rim, height, 0.0).astype(np.float32), np.ones((3, 3), np.uint8))
        cells = np.stack([cols, rows], axis=1).astype(float)
        angle = line_direction(cells)
        a = np.array([np.cos(angle), np.sin(angle)])
        b = np.array([-a[1], a[0]])
        for a0, a1 in _spans(line_positions(cells @ a, MIN_SIDE_RUN_M / cell_m), shortest, longest):
            for b0, b1 in _spans(line_positions(cells @ b, MIN_SIDE_RUN_M / cell_m), shortest, longest):
                long_a = (a1 - a0) >= (b1 - b0)
                candidate = Rim((a0 + a1) / 2 * a + (b0 + b1) / 2 * b, angle if long_a else angle + np.pi / 2,
                                max(a1 - a0, b1 - b0), min(a1 - a0, b1 - b0), wall_m)
                row, col = (np.concatenate(part) for part in zip(*_outline(candidate.corners())))
                inside = (col >= 0) & (col < rim.shape[1]) & (row >= 0) & (row < rim.shape[0])
                on_rim = near_rim[row[inside], col[inside]]
                if on_rim.any():
                    found.append((on_rim.sum() / len(row), float(top_height[row[inside], col[inside]][on_rim].mean()), candidate))
    if not found:
        return None
    # The box is the rectangle with the largest share of its outline on wall top. The
    # depth sensor shows the outer face of a wall that a camera looks at as a second,
    # lower ridge a few centimeters outside the wall (wood grain running along the
    # sensor's baseline gives it little to match on), and latches and handles add to
    # that. When two rectangles are covered about equally, the one with the higher
    # walls is the box.
    best = max(share for share, _, _ in found)
    return max((f for f in found if f[0] >= best - OUTLINE_TIE), key=lambda f: f[1])[2]


def _on_walls(height: np.ndarray, rim: Rim, cell_m: float) -> Rim:
    """Move each side of a rectangle onto the middle of the wall top it lies on."""
    a, b = rim.axes()
    rows, cols = np.nonzero(_rim_cells(height, rim.wall_m, cell_m))
    rel = np.stack([cols, rows], axis=1) - rim.center
    u, v = rel @ a, rel @ b
    band = WALL_BAND_M / cell_m
    ends, tops = {}, []
    for name, across, along, half, half_other in (("u", u, v, rim.length / 2, rim.width / 2), ("v", v, u, rim.width / 2, rim.length / 2)):
        for sign in (-1, 1):
            near = (np.abs(across - sign * half) <= band) & (np.abs(along) <= half_other)
            # Fewer than five cells are too few to place a wall, so that side stays where it was.
            ends[name, sign] = float(np.median(across[near])) if near.sum() >= 5 else sign * half
            tops.append(height[rows[near], cols[near]])
    center = rim.center + (ends["u", -1] + ends["u", 1]) / 2 * a + (ends["v", -1] + ends["v", 1]) / 2 * b
    return Rim(center, rim.angle, ends["u", 1] - ends["u", -1], ends["v", 1] - ends["v", -1], float(np.median(np.concatenate(tops))))


def find_partition(height: np.ndarray, rim: Rim, cell_m: float) -> tuple[float, float, float, float, float, float] | None:
    """The straight ridge across a box that is higher than its walls.

    Returns ``(u0, slope, v_from, v_to, top, cover)``: the line ``u = u0 + slope * v``
    in the rectangle's own frame (cells), the extent of the ridge along ``v``, the
    height of its top and the share of the box's width it was seen along. None when
    there is no such ridge.
    """
    a, b = rim.axes()
    rows, cols = np.nonzero(height >= rim.wall_m + PARTITION_ABOVE_WALL_M)
    rel = np.stack([cols, rows], axis=1) - rim.center
    u, v = rel @ a, rel @ b
    inside = (np.abs(u) <= rim.length / 2) & (np.abs(v) <= rim.width / 2)
    if inside.sum() < MIN_PARTITION_COVER * rim.width:
        return None
    u, v, tall = u[inside], v[inside], height[rows[inside], cols[inside]]
    first, counts = _counts_along(u)
    u0, slope = first + float(np.argmax(counts)) + 0.5, 0.0
    band = PARTITION_BAND_M / cell_m
    # Start from everything near the most crowded position along the box. Then fit a
    # line and keep what lies on it, three times.
    on_line = np.abs(u - u0) <= 2 * band
    for _ in range(3):
        if on_line.sum() < MIN_PARTITION_COVER * rim.width:
            return None
        slope, u0 = np.polyfit(v[on_line], u[on_line], 1)
        on_line = np.abs(u - u0 - slope * v) <= band
    if not on_line.any():
        return None
    cover = len(np.unique(np.floor(v[on_line]))) / rim.width
    return float(u0), float(slope), float(v[on_line].min()), float(v[on_line].max()), float(np.percentile(tall[on_line], 90)), float(cover)


def _cells_over(box: Box, region: Region, shape: tuple[int, int], side: int, cell_m: float) -> np.ndarray:
    """Mask of the map cells whose centers lie over the content of one compartment."""
    xs, ys = region.grid(cell_m)
    gx, gy = np.meshgrid(xs[: shape[1]], ys[: shape[0]])
    return box.over(np.stack([gx, gy], axis=-1), side, CONTENT_INSET_M)


def find_box(still: np.ndarray, region: Region, cell_m: float) -> tuple[Box, float] | None:
    """Find the box in a map of the fixed scene.

    Returns the box, described from an arbitrary end, and a score between 0 and 1
    for how much of a Box and Blocks box was actually seen: the share of the rim
    found at one height (the mean over its sides, leaving out the side seen least),
    times the share of the width along which the partition was found. None when the
    scene holds no such box.
    """
    height = np.nan_to_num(still, nan=0.0).astype(np.float32)
    rim = find_rim(height, cell_m)
    if rim is None:
        return None
    rim = _on_walls(height, rim, cell_m)
    partition = find_partition(height, rim, cell_m)
    if partition is None:
        return None
    u0, slope, v_from, v_to, top, cover = partition
    if cover < MIN_PARTITION_COVER or min(rim.length / 2 + u0, rim.length / 2 - u0) < MIN_COMPARTMENT_SHARE * rim.length:
        return None
    near_rim = cv2.dilate(_rim_cells(height, rim.wall_m, cell_m).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
    # The patient's arm reaches over the wall on their side for most of a test and
    # hides part of it. It is still a box, so the side seen least is left out of the
    # score.
    seen = float(np.sort(rim_support(near_rim, rim.corners()))[1:].mean())
    box = Box(center=tuple(float(c) for c in region.point_of(rim.center, cell_m)), angle=float(rim.angle), length=rim.length * cell_m,
              width=rim.width * cell_m, wall_m=rim.wall_m, floor_m=0.0, partition_u=u0 * cell_m, partition_slope=slope,
              partition_span=(v_from * cell_m, v_to * cell_m), partition_top_m=top)
    # The floor is the lowest surface seen inside the walls, unless blocks cover it.
    inside = _cells_over(box, region, still.shape, SOURCE, cell_m) | _cells_over(box, region, still.shape, TARGET, cell_m)
    within = still[inside & np.isfinite(still)]
    if len(within) == 0 or np.percentile(within, 5) > rim.wall_m - RIM_TOLERANCE_M:
        return None  # level with its rim: a block of wood, not a box
    return replace(box, floor_m=float(min(np.percentile(within, 5), MAX_FLOOR_M))), seen * min(1.0, cover)


def heap_depth(still: np.ndarray, inside: np.ndarray, floor_m: float) -> float | None:
    """Mean depth of what lies in a compartment (meters); None if too little of it is seen to say."""
    seen = still[inside & np.isfinite(still)]
    if len(seen) < MIN_SEEN_SHARE * inside.sum():
        return None
    return float(np.clip(seen - floor_m, 0.0, None).mean())


def source_side(depth: dict[int, float | None]) -> int | None:
    """Which compartment holds the blocks, from how deep they lie in each; None if neither can be seen into."""
    known = [side for side in (SOURCE, TARGET) if depth[side] is not None]
    if len(known) == 2:
        return max(known, key=lambda side: depth[side])
    if len(known) == 1:
        return known[0] if depth[known[0]] >= MIN_HEAP_M else -known[0]
    return None


def _time_span(scene: TableScene) -> tuple[float, float]:
    """Span of the recording timeline during which every linked camera delivers frames."""
    starts = [cam.color_time[0] + scene.rig.time_offset_s.get(s, 0.0) for s, cam in scene.cameras.items()]
    ends = [cam.color_time[-1] + scene.rig.time_offset_s.get(s, 0.0) for s, cam in scene.cameras.items()]
    return float(max(starts)), float(min(ends))


def _search_region(scene: TableScene, skeleton: Skeleton3D) -> Region:
    """Part of the table to look for the box in: where the cameras look and where hands have been."""
    regions = [scene.working_region()]
    tips = [hand.xyz[:, list(FINGERTIPS), :2].reshape(-1, 2) for hand in skeleton.hands]
    if tips and np.isfinite(np.concatenate(tips)).any():
        regions.append(scene.working_region(np.concatenate(tips)))
    return Region(min(r.x0 for r in regions), min(r.y0 for r in regions), max(r.x1 for r in regions), max(r.y1 for r in regions))


def _map_stack(scene: TableScene, region: Region, times: np.ndarray) -> np.ndarray:
    return np.stack([scene.height_map(float(t), region, CELL_M) for t in times])


def locate(scene: TableScene, skeleton: Skeleton3D) -> dict | None:
    """Find the Box and Blocks box on the table; None if there is none."""
    region = _search_region(scene, skeleton)
    start, end = _time_span(scene)
    maps = _map_stack(scene, region, np.linspace(start, end, LOOKS + 2)[1:-1])
    # The whole recording gives the cleanest map. The first third shows where the box
    # was at the beginning, which is where the analysis starts. The two agree unless
    # the box was pushed part-way through. In that case the box is in one place for
    # only part of the looks, and the map of all looks shows it blurred or not at all.
    # If neither the whole recording nor the first third shows a box, the second
    # and the last third are tried in turn.
    third = LOOKS // 3
    looks, found = maps, find_box(still_heights(maps), region, CELL_M)
    for part in (maps[:third], maps[third:2 * third], maps[2 * third:]):
        early = find_box(still_heights(part), region, CELL_M)
        if early is not None and (found is None or displacement(early[0], found[0]) > MOVE_TOLERANCE_M):
            looks, found = part, early
        if found is not None:
            break
    if found is None:
        return None
    box, score = found

    # The blocks start in the source compartment: the fuller one early on (in the
    # first third of the recording, or in the third the box was found in).
    early = still_heights(looks[:third])
    depth = {side: heap_depth(early, _cells_over(box, region, early.shape, side, CELL_M), box.floor_m) for side in (SOURCE, TARGET)}
    source = source_side(depth)
    if source == TARGET:
        box, depth = box.turned(), {SOURCE: depth[TARGET], TARGET: depth[SOURCE]}
    return {
        "score": round(score, 3),
        **box.to_dict(),
        # Mean depth of the blocks in each compartment in those early looks (meters,
        # None where no camera sees in). The choice of the source is based on this.
        "blocks_at_start_m": {"source": None if depth[SOURCE] is None else round(depth[SOURCE], 4),
                              "target": None if depth[TARGET] is None else round(depth[TARGET], 4)},
        "source_known": source is not None,
        "display": _display(box),
    }


def _display(box: Box) -> dict:
    """What the app draws: compartment centers, the rim, and the partition board."""
    rim = np.column_stack([box.corners(), np.full(4, box.wall_m)])
    ends = box.world(box.partition_u + box.partition_slope * np.array(box.partition_span), box.partition_span)
    board = [[*ends[0], box.floor_m], [*ends[1], box.floor_m], [*ends[1], box.partition_top_m], [*ends[0], box.partition_top_m]]
    sites = [[*box.compartment_center(side), box.floor_m] for side in (SOURCE, TARGET)]
    return {"sites": np.round(sites, 4).tolist(), "outline": np.round(np.vstack([rim, rim[:1]]), 4).tolist(),
            "partition": np.round(board, 4).tolist()}


# ---------------------------------------------------------------------------
# The blocks: what lies in a compartment, and when it changed
# ---------------------------------------------------------------------------


@dataclass
class Change:
    """What changed in one compartment between two successive readings."""

    start: float  # last look of the reading before
    end: float  # first look after which the compartment could be read again
    rose_m2: float  # largest patch that got higher
    fell_m2: float  # largest patch that got lower
    reach_m2: float  # largest area above the opening at any look in between at which the opening could be seen
    reached_at: float | None = None  # first look in between at which something was reaching in
    rose_at: tuple[float, float, float] | None = None  # world position of the middle of the patch that rose
    emptied: bool = False  # the compartment had gained more than one block since its first reading, and none is left
    seen_throughout: bool = True  # the compartment could be seen at every look in between

    @property
    def by_an_arm(self) -> bool | None:
        """Whether something the size of an arm reached in between the readings: True, False or None.

        None means no arm was seen, but the compartment was out of sight at some look
        in between, so an arm may have come and gone.
        """
        return True if self.reach_m2 >= MIN_ARM_M2 else False if self.seen_throughout else None

    @property
    def arrived(self) -> bool:
        """The compartment holds one more block.

        A hand that puts a block on a heap often topples others (at 15 of the 46
        arrivals seen in the demo recording, a patch fell as well). So after an arm
        reached in, a patch that got higher is enough. With no arm, blocks either
        moved on their own or were thrown in, and a heap that collapses moves blocks
        without adding any. In that case the patch that rose must be at least twice
        the size of the largest patch that fell. The same condition applies when it
        is unknown whether an arm reached in.
        """
        return self.rose_m2 >= MIN_PATCH_M2 and (self.by_an_arm is True or self.rose_m2 >= 2 * self.fell_m2)

    @property
    def taken(self) -> bool:
        """An arm reached in and the compartment holds one block less.

        Blocks that are only pushed around leave one patch higher for each that got
        lower, so the patch that fell must be at least twice the size of the largest
        patch that rose.
        """
        return self.by_an_arm is True and self.fell_m2 >= MIN_PATCH_M2 and self.fell_m2 >= 2 * self.rose_m2


def _block_like(changed: np.ndarray) -> np.ndarray:
    """A mask with every part removed that is only one cell wide, in either direction.

    Along the edges of blocks the depth sensor flickers between two surfaces, and a
    block is several cells wide.
    """
    two_by_two = np.ones((2, 2), np.uint8)
    # Erode toward one corner and dilate back from the other, so that what is left stays in place.
    return cv2.dilate(cv2.erode(changed.astype(np.uint8), two_by_two, anchor=(1, 1)), two_by_two, anchor=(0, 0))


def largest_patch(changed: np.ndarray, cell_m: float) -> tuple[float, tuple[float, float] | None]:
    """Area (m2) and middle (row, col) of the largest block-like patch of a mask."""
    count, _, stats, centers = cv2.connectedComponentsWithStats(_block_like(changed), connectivity=8)
    if count < 2:
        return 0.0, None
    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    return float(stats[k, cv2.CC_STAT_AREA]) * cell_m * cell_m, (float(centers[k][1]), float(centers[k][0]))


def compare_readings(new: np.ndarray, old: np.ndarray, cell_m: float) -> tuple[float, float, tuple[float, float] | None]:
    """Largest patch that rose and largest that fell between two readings, and where the first is."""
    with missing_is_fine():
        rose, rose_at = largest_patch(new - old >= MIN_CHANGE_M, cell_m)
        fell, _ = largest_patch(old - new >= MIN_CHANGE_M, cell_m)
    return rose, fell, rose_at


def standing(new: np.ndarray, old: np.ndarray, cell_m: float) -> float:
    """Area (m2) over which one reading is higher than another, in block-like patches."""
    with missing_is_fine():
        return float(_block_like(new - old >= MIN_CHANGE_M).sum()) * cell_m * cell_m


def _reading(heights: np.ndarray) -> np.ndarray:
    """One reading of a compartment from a few looks in a row: for each cell, the median of the looks that saw it."""
    ordered = np.sort(heights, axis=0)  # looks that did not see a cell sort to the end
    seen = np.isfinite(heights).sum(axis=0)
    # The middle one of an odd number of values, the mean of the middle two of an even number.
    lower, upper = (np.take_along_axis(ordered, rank[None], axis=0)[0] for rank in (np.maximum(seen - 1, 0) // 2, seen // 2))
    return (lower + upper) / 2


def read_changes(times: np.ndarray, states: np.ndarray, heights: np.ndarray, above_m2: np.ndarray, cell_m: float,
                 corner_xy: tuple[float, float] = (0.0, 0.0)) -> list[Change]:
    """Follow what lies in one compartment through a series of looks at it.

    ``states`` names each look ``FREE``, ``REACHED_INTO`` or ``UNKNOWN``; ``heights``
    is (looks, rows, cols), NaN outside the compartment and where nothing was seen;
    ``above_m2`` is the area above the opening at each look (NaN where that is not
    known); ``corner_xy`` is the world position of the middle of the first cell.

    The compartment is read wherever ``SETTLED_LOOKS`` or more free looks follow one
    another. One change is returned for every stretch between two such runs,
    whether or not anything differs across it, and one for every time the
    compartment changed within a run, with nothing reaching in. A change emptied
    the compartment if, compared with its first reading, it held more than one
    extra block before the change and none after.
    """
    free = states == FREE
    edges = np.flatnonzero(np.diff(np.concatenate([[False], free, [False]]).astype(np.int8)))
    runs = [(a, b) for a, b in zip(edges[::2], edges[1::2]) if b - a >= SETTLED_LOOKS]

    def reading(k: int) -> np.ndarray:
        return _reading(heights[k:k + SETTLED_LOOKS])

    def at_rest(k: int, b: int) -> int:
        """The first look from which a reading shows at rest what was moving at look ``k``, or the last reading of the run if the run ends before that."""
        return min(k + int(np.searchsorted(times[k:b], times[k] + SETTLING_S)), b - SETTLED_LOOKS)

    def change(old: np.ndarray, new: np.ndarray, a: int, b: int) -> Change:
        rose, fell, at = compare_readings(new, old, cell_m)
        reaching = np.flatnonzero(states[a + 1:b] == REACHED_INTO)
        where = None
        if at is not None and np.isfinite(new[round(at[0]), round(at[1])]):
            where = (round(corner_xy[0] + at[1] * cell_m, 4), round(corner_xy[1] + at[0] * cell_m, 4), round(float(new[round(at[0]), round(at[1])]), 4))
        return Change(float(times[a]), float(times[b]), rose, fell, float(np.nanmax(above_m2[a + 1:b], initial=0.0)),
                      float(times[a + 1 + reaching[0]]) if len(reaching) else None, where,
                      standing(old, first, cell_m) > ONE_BLOCK_M2 and standing(new, first, cell_m) < MIN_PATCH_M2,
                      bool((states[a + 1:b] != UNKNOWN).all()))

    changes: list[Change] = []
    first = None  # what the compartment held when it was first read
    before = None  # the last look of the run before, and what the compartment held then
    for a, b in runs:
        k = at_rest(a, b)
        held = reading(k)
        first = held if first is None else first
        if before is not None:
            changes.append(change(before[1], held, before[0], a))
        # Nothing reaches in for the rest of the run. If a reading still differs from
        # the last one, a block was thrown in or a heap gave way.
        k += 1
        while k <= b - SETTLED_LOOKS:
            if max(compare_readings(reading(k), held, cell_m)[:2]) >= MIN_PATCH_M2:
                rested = at_rest(k, b)
                changes.append(change(held, reading(rested), k - 1, k + SETTLED_LOOKS - 1))
                held, k = reading(rested), rested
            k += 1
        before = (b - 1, reading(b - SETTLED_LOOKS))
    return changes


def run_lengths(times: np.ndarray, states: np.ndarray, step: float) -> list[list]:
    """Per-look states as ``[from, to, state]`` runs."""
    runs: list[list] = []
    for t, state in zip(times, states):
        if runs and runs[-1][2] == state:
            runs[-1][1] = round(float(t + step), 3)
        else:
            runs.append([round(float(t), 3), round(float(t + step), 3), str(state)])
    return runs


# ---------------------------------------------------------------------------
# Watching the box through the recording
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HalfWall:
    """One half of one wall of the box, as cells of a height map around it."""

    cells: np.ndarray  # the cells in a band along the wall, as flat indices into the map
    across: np.ndarray  # how far each lies from the line of the wall (meters)
    step: np.ndarray  # which cell-long step along the wall each belongs to
    steps: int  # how many such steps the half wall is long


@dataclass
class Layout:
    """Which cells of a height map around the box belong to which part of it."""

    region: Region
    inside: dict[int, np.ndarray]  # per compartment: mask of the cells over its content
    crop: dict[int, tuple[slice, slice]]  # per compartment: the part of the map that holds those cells
    half_walls: list[HalfWall]


def layout(box: Box, cell_m: float) -> Layout:
    corners = box.corners()
    low, high = corners.min(axis=0) - WATCH_MARGIN_M, corners.max(axis=0) + WATCH_MARGIN_M
    region = Region(float(low[0]), float(low[1]), float(high[0]), float(high[1]))
    xs, ys = region.grid(cell_m)
    u, v = box.frame(np.stack(np.meshgrid(xs, ys), axis=-1))
    inside = {side: _cells_over(box, region, u.shape, side, cell_m) for side in (SOURCE, TARGET)}
    crop = {}
    for side, mask in inside.items():
        rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
        crop[side] = (slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1))
    half_walls = []
    for across, along, half in ((u + box.length / 2, v, box.width / 2), (u - box.length / 2, v, box.width / 2),
                                (v + box.width / 2, u, box.length / 2), (v - box.width / 2, u, box.length / 2)):
        for sign in (-1, 1):
            cells = np.flatnonzero((np.abs(across) <= WALL_BAND_M) & (sign * along >= 0) & (sign * along <= half))
            half_walls.append(HalfWall(cells, across.ravel()[cells], (np.abs(along.ravel()[cells]) / cell_m).astype(int), int(half / cell_m) + 1))
    return Layout(region, inside, crop, half_walls)


def wall_offsets(height: np.ndarray, plan: Layout, wall_m: float, cell_m: float) -> np.ndarray:
    """How far each half of each wall is found from its expected position in one look, measured across the wall (meters).

    Infinite for a half wall that is in view and not there; NaN for one that is hidden.
    """
    rim = _rim_cells(np.nan_to_num(height, nan=0.0).astype(np.float32), wall_m, cell_m).ravel()
    with missing_is_fine():
        low = (height < wall_m - RIM_TOLERANCE_M).ravel()
    offsets = np.full(len(plan.half_walls), np.nan)
    for k, wall in enumerate(plan.half_walls):
        on_rim = rim[wall.cells]
        # The row of cells along the line of the wall, or the two rows on either side of a line that runs between cells.
        on_line = np.abs(wall.across) <= 0.75 * cell_m
        if len(np.unique(wall.step[on_rim])) >= WALL_SEEN_SHARE * wall.steps:
            offsets[k] = np.median(wall.across[on_rim])
        elif low[wall.cells[on_line]].sum() >= 0.5 * on_line.sum():
            offsets[k] = np.inf
    return offsets


def _hands_inside(skeleton: Skeleton3D, box: Box, side: int, times: np.ndarray) -> np.ndarray:
    """For each look, whether a tracked hand is down in one compartment: any of its joints is over the compartment
    and no more than ``REACH_ABOVE_M`` above the wall tops."""
    inside = np.zeros(len(times), dtype=bool)
    if len(skeleton.time) < 2:
        return inside
    step = float(skeleton.time[1] - skeleton.time[0])
    nearest = np.clip(np.round((times - skeleton.time[0]) / step).astype(int), 0, len(skeleton.time) - 1)
    for hand in skeleton.hands:
        with missing_is_fine():
            low = (box.over(hand.xyz, side, 0.0) & (hand.xyz[..., 2] <= box.wall_m + REACH_ABOVE_M)).any(axis=1)
        # A look and the nearest hand sample are not always from the same instant.
        for shift in (-1, 0, 1):
            inside |= low[np.clip(nearest + shift, 0, len(low) - 1)]
    return inside


@dataclass
class Watched:
    """The result of watching the box."""

    placements: list[tuple[float, float, Box]] = field(default_factory=list)  # (from, until, the box as it was then)
    changes: dict[int, list[Change]] = field(default_factory=lambda: {SOURCE: [], TARGET: []})  # per compartment
    times: list[float] = field(default_factory=list)  # one entry per look
    states: dict[int, list[str]] = field(default_factory=lambda: {SOURCE: [], TARGET: []})  # per compartment, per look
    above: dict[int, list[float]] = field(default_factory=lambda: {SOURCE: [], TARGET: []})  # area above each opening (m2); NaN where that is not known
    unrecorded: list[bool] = field(default_factory=list)  # per look: no camera took a picture of the box then
    lost: list[tuple[float, float]] = field(default_factory=list)  # stretches in which the box could not be made out


def _views(scene: TableScene, region: Region, t: float) -> dict[str, np.ndarray]:
    """The height map of each camera on its own at one instant.

    If a camera took no depth image within ``READ_STEP_S`` of the instant, because
    frames were lost, its map is all NaN. It is not filled with what the camera
    saw at another time.
    """
    views = {}
    for serial in scene.serials:
        if scene.depth_index_near(serial, t, READ_STEP_S) is not None:
            views[serial] = scene.height_map(t, region, CELL_M, serials=[serial])
        else:
            columns, rows = region.grid(CELL_M)
            views[serial] = np.full((len(rows), len(columns)), np.nan, np.float32)
    return views


def _read_placement(scene: TableScene, skeleton: Skeleton3D, box: Box, looks: np.ndarray, out: Watched) -> int:
    """Read the compartments look by look for as long as the box stays where it is.

    Appends to ``out`` and returns how many of ``looks`` were read with the box in
    place (zero if the walls are not where the box was measured at any of the first
    ``SETTLED_LOOKS`` of them).
    """
    plan = layout(box, CELL_M)
    cells = {side: plan.inside[side][plan.crop[side]] for side in (SOURCE, TARGET)}
    reader: dict[int, str] = {}
    heights: dict[int, list[np.ndarray]] = {SOURCE: [], TARGET: []}
    above: dict[int, list[float]] = {SOURCE: [], TARGET: []}
    unrecorded: list[bool] = []
    offsets: list[np.ndarray] = []
    astray = 0
    for t in looks:
        seen = _views(scene, plan.region, float(t))
        pooled = np.fmax.reduce(list(seen.values()))  # the highest surface any camera saw
        if not reader and np.isfinite(pooled).any():
            # Each compartment is read by the one camera that sees most of it. Another
            # camera sees at best a strip of it over the partition, at a grazing angle
            # where its depth is unstable. Combining the two makes patches of up to
            # 4 cm2 come and go in the untouched heap of the demo recording.
            reader = {side: max(seen, key=lambda serial: np.isfinite(seen[serial][plan.inside[side]]).sum()) for side in (SOURCE, TARGET)}
        offsets.append(wall_offsets(pooled, plan, box.wall_m, CELL_M))
        # At first the walls have to be where the box was measured, to within a wall's
        # thickness. After more than ``SETTLED_LOOKS`` looks, they have to stay within
        # ``MOVE_TOLERANCE_M`` of their usual position. A pushed box moves as one
        # piece: both end walls move when it is pushed along its length, both long
        # walls when it is pushed across, and all four when it is turned. A single
        # half wall out of place is a hand lying on it or hiding it from the camera.
        with missing_is_fine():
            settled = len(offsets) > SETTLED_LOOKS
            usual = np.nan_to_num(np.nanmedian(np.where(np.isfinite(offsets), offsets, np.nan), axis=0)) if settled else 0.0
            astray = astray + 1 if (np.abs(offsets[-1] - usual) > (MOVE_TOLERANCE_M if settled else WALL_REACH_M)).sum() >= 2 else 0
        if astray and not settled:
            return 0  # still on its way to this place, or not here at all
        if astray == SETTLED_LOOKS:
            break
        unrecorded.append(not np.isfinite(pooled).any())
        for side in (SOURCE, TARGET):
            own = seen[reader[side]] if reader else pooled
            heights[side].append(np.where(cells[side], own[plan.crop[side]], np.nan))
            over = pooled[plan.crop[side]][cells[side]]
            with missing_is_fine():
                # If the space over the opening is not seen, what is there is unknown (NaN), which is different from nothing being there.
                above[side].append(float((over > box.wall_m + REACH_ABOVE_M).sum()) * CELL_M**2 if np.isfinite(over).any() else np.nan)
    # The looks that revealed the move already show the box out of place, so they are dropped.
    read = len(heights[SOURCE]) - (SETTLED_LOOKS - 1 if astray == SETTLED_LOOKS else 0)
    times = looks[:read]
    for side in (SOURCE, TARGET):
        stack, reach = np.stack(heights[side][:read]), np.array(above[side][:read])
        in_view = np.isfinite(stack).sum(axis=(1, 2)) >= MIN_SEEN_SHARE * cells[side].sum()
        states = np.where((reach >= MIN_REACH_M2) | _hands_inside(skeleton, box, side, times), REACHED_INTO, np.where(in_view, FREE, UNKNOWN))
        rows, cols = plan.crop[side]
        corner = plan.region.point_of(np.array([cols.start, rows.start], dtype=float), CELL_M)
        out.changes[side] += read_changes(times, states, stack, reach, CELL_M, (float(corner[0]), float(corner[1])))
        out.states[side] += states.tolist()
        out.above[side] += reach.tolist()
    out.times += times.tolist()
    out.unrecorded += unrecorded[:read]
    return read


def reached_in(times: np.ndarray, above_m2: np.ndarray, at: float | None) -> tuple[float, float] | None:
    """When an arm came to reach into a compartment: the last look at which none did, and the first at which one did.

    ``above_m2`` is the area above the opening at each look (NaN where that is not
    known). A visit lasts until a look shows the opening clear. The arm has arrived
    at the first look of the visit that shows something the size of an arm; before
    that, the fingers of a hand waiting on the rim may be all that shows. The visit
    used is the one in progress at time ``at``, or the first visit if ``at`` is
    None. Returns None if the looks do not show an arm arriving: either none
    reached in, or one was already reaching in at the first look that shows
    anything.
    """
    known = np.isfinite(above_m2)
    with missing_is_fine():
        clear, arm = above_m2 < MIN_REACH_M2, above_m2 >= MIN_ARM_M2
    edges = np.flatnonzero(np.diff(np.concatenate([[False], ~clear, [False]]).astype(np.int8)))
    for a, b in zip(edges[::2], edges[1::2]):
        if arm[a:b].any() and (at is None or times[a] <= at < (times[b] if b < len(times) else np.inf)):
            came = a + int(np.argmax(arm[a:b]))
            before = np.flatnonzero(known[:came])
            return (float(times[before[-1]]), float(times[came])) if len(before) else None
    return None


def reached_over(times: np.ndarray, above_m2: np.ndarray, in_view: np.ndarray, since: float, until: float) -> bool | None:
    """Whether the looks showed something over a compartment's opening between two instants: True, False or None.

    ``above_m2`` is the area above the opening at each look, and ``in_view`` is
    whether the compartment could be seen into then. The looks checked run from the
    last one at or before ``since`` to the first one at or after ``until``. True if
    something was reaching in at any of them. False if the compartment was in view
    at all of them and nothing was. None otherwise.
    """
    if not len(times):
        return None
    first = max(int(np.searchsorted(times, since, side="right")) - 1, 0)
    last = min(int(np.searchsorted(times, until)), len(times) - 1)
    with missing_is_fine():
        if (above_m2[first:last + 1] >= MIN_REACH_M2).any():
            return True
    return False if in_view[first:last + 1].all() else None


def _lose(out: Watched, looks: np.ndarray) -> None:
    """Record looks at which the box could not be made out. Both compartments are unknown at those looks."""
    if out.lost and out.times and out.lost[-1][1] >= looks[0] - READ_STEP_S / 2:
        out.lost[-1] = (out.lost[-1][0], float(looks[-1] + READ_STEP_S))
    else:
        out.lost.append((float(looks[0]), float(looks[-1] + READ_STEP_S)))
    out.times += looks.tolist()
    out.unrecorded += [False] * len(looks)
    for side in (SOURCE, TARGET):
        out.states[side] += [UNKNOWN] * len(looks)
        out.above[side] += [np.nan] * len(looks)


def watch(scene: TableScene, skeleton: Skeleton3D, box: Box) -> Watched:
    """Look at both compartments throughout the recording, following the box if it is moved."""
    start, end = _time_span(scene)
    looks = np.arange(start, end, READ_STEP_S)
    stretch, step = int(round(RELOCATE_S / READ_STEP_S)), int(round(RELOCATE_STEP_S / READ_STEP_S))
    search = _search_region(scene, skeleton)
    out = Watched()
    # Start with the box as located. A box found by a new search is tried at the looks
    # before ``try_until``. After those, the search is run again.
    placed, try_until, k = box, 0, 0
    while k < len(looks):
        if placed is None:
            times = looks[k:k + stretch]
            found = find_box(still_heights(_map_stack(scene, search, times[np.linspace(0, len(times) - 1, RELOCATE_LOOKS).astype(int)])), search, CELL_M)
            try_until = k + len(times[:step])
            if found is None:
                _lose(out, times[:step])
                k = try_until
                continue
            # A box found again is described from the same end as before.
            placed = found[0] if np.cos(found[0].angle - box.angle) > 0 else found[0].turned()
        read = _read_placement(scene, skeleton, placed, looks[k:], out)
        if read:
            out.placements.append((float(looks[k]) if k else -np.inf, float(looks[k + read]) if k + read < len(looks) else np.inf, placed))
            k, placed = k + read, None
        elif k < try_until:
            # The box was found in the stretch that begins here, but it is not yet at rest in that position at this look.
            _lose(out, looks[k:k + 1])
            k += 1
        else:
            placed = None
    return out


def _nearest_look(time: np.ndarray, watched: Watched) -> np.ndarray:
    """For each instant of the hands' timeline, the index of the look at the box nearest to it."""
    return np.clip(np.round((time - watched.times[0]) / READ_STEP_S).astype(int), 0, len(watched.times) - 1)


# ---------------------------------------------------------------------------
# The hand: where its fingertips are in relation to the partition
# ---------------------------------------------------------------------------


@dataclass
class Track:
    """One hand in relation to the box, at every instant of the skeleton's timeline."""

    side: np.ndarray  # SOURCE or TARGET while the fingertips are over that compartment, else 0
    lead: np.ndarray  # how far the fingertips are past the partition plane (meters, toward the target); NaN if not tracked
    place: np.ndarray  # (instants, 2, 3) middle of the palm and middle of the fingertips, world frame; NaN if not tracked
    source: np.ndarray  # index in ``skeleton.hands`` of the tracker's hand each instant is taken from; -1 where the hand is not followed
    down: np.ndarray  # whether the fingertips are down at the blocks: over the source compartment and more than ``SIDE_MARGIN_M`` below the top of the partition


def fingertip_side(across: np.ndarray, over_source: np.ndarray, over_target: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Over which compartment a hand's fingertips are, and how far past the partition.

    ``across`` is (instants, fingertips): each fingertip's distance past the partition
    plane, NaN where it is not tracked; ``over_source`` and ``over_target`` say
    whether it lies over that compartment's opening.

    "The fingertips" means two of them. A block is held by at least two, and a
    single keypoint that jumps for one frame must not carry the hand across. The
    distance returned is that of the second most advanced fingertip (or of the only
    one, if only one is tracked). The hand is over the target compartment while
    that distance is ``SIDE_MARGIN_M`` or more and two fingertips that far across
    are over its opening. It is over the source compartment while the distance is
    that far on the other side (so at most one fingertip is not clearly there) and
    two fingertips that far on that side are over that opening. Where only one
    fingertip is tracked, that one is enough. Otherwise the hand is over neither.
    """
    tracked = np.isfinite(across)
    needed = np.minimum(2, tracked.sum(axis=1))
    ordered = np.sort(np.where(tracked, across, -np.inf), axis=1)
    lead = np.where(needed > 0, np.where(needed == 2, ordered[:, -2], ordered[:, -1]), np.nan)
    with missing_is_fine():
        at_target = (needed > 0) & ((over_target & (across >= SIDE_MARGIN_M)).sum(axis=1) >= needed)
        at_source = (lead <= -SIDE_MARGIN_M) & ((over_source & (across <= -SIDE_MARGIN_M)).sum(axis=1) >= needed)
    return np.where(at_target, TARGET, np.where(at_source, SOURCE, 0)), lead


def _well_tracked(hand: Hand3D, joints: tuple[int, ...]) -> np.ndarray:
    """Positions (instants, joints, 3) of some joints of a hand, NaN where a joint is missing or too uncertain to use."""
    usable = (hand.state[:, list(joints)] != MISSING) & (hand.error_mm[:, list(joints)] <= MAX_JOINT_ERROR_MM)
    return np.where(usable[..., None], hand.xyz[:, list(joints)], np.nan)


def follow(hand: Hand3D, index: int, time: np.ndarray, placements: list[tuple[float, float, Box]]) -> Track:
    """Place one hand (number ``index`` among the tracker's hands) relative to the box as it was at each instant."""
    tips = _well_tracked(hand, FINGERTIPS)
    with missing_is_fine():
        place = np.stack([np.nanmean(_well_tracked(hand, PALM), axis=1), np.nanmean(tips, axis=1)], axis=1)
    track = Track(np.zeros(len(time), dtype=int), np.full(len(time), np.nan), place, np.where(np.isfinite(place[:, 0]).all(axis=1), index, -1),
                  np.zeros(len(time), dtype=bool))
    for since, until, box in placements:
        now = (time >= since) & (time < until)
        over_source = box.over(tips[now], SOURCE, WALL_HALF_M)
        track.side[now], track.lead[now] = fingertip_side(box.across(tips[now]), over_source, box.over(tips[now], TARGET, WALL_HALF_M))
        # Down at the blocks means below the top of the partition by more than the uncertainty of a fingertip's
        # position. A hand holding a block over the partition is not that low. Two fingertips are required, as for the side.
        with missing_is_fine():
            low = (over_source & (tips[now][..., 2] < box.partition_top_m - SIDE_MARGIN_M)).sum(axis=1)
        track.down[now] = (track.side[now] == SOURCE) & (low >= np.minimum(2, np.isfinite(tips[now][..., 2]).sum(axis=1)))
    return track


def as_one(tracks: list[Track]) -> Track:
    """Several tracks of one hand as a single track: at each instant, the values of the first track that has the hand."""
    whole = Track(*(getattr(tracks[0], kept.name).copy() for kept in fields(Track)))
    for track in tracks[1:]:
        fill = (whole.source < 0) & (track.source >= 0)
        for kept in fields(Track):
            getattr(whole, kept.name)[fill] = getattr(track, kept.name)[fill]
    return whole


@dataclass
class Trip:
    """One trip of a hand from the blocks in the source compartment to above the target compartment."""

    since: float  # when the fingertips came down to the blocks before it
    left_source: float  # the last instant they were over the source compartment
    crossed: float  # when they passed the partition plane
    crossing_seen: bool  # they were tracked as they passed it; otherwise ``crossed`` is the middle of the gap
    over_target: float  # the first instant they were over the target compartment
    left_target: float  # the last instant they were over it
    reach_m: float  # the farthest they got past the partition plane
    back: float | None = None  # the first instant they were down at the blocks again


def excursions(time: np.ndarray, side: np.ndarray, lead: np.ndarray, down: np.ndarray) -> list[Trip]:
    """The trips of one hand over the partition, from where its fingertips were at each instant.

    A trip begins when fingertips that were down at the blocks (``down``) are next
    found over the target compartment, however long that took and whatever was or
    was not tracked in between. It is one trip until they are down at the blocks
    again. A carry has to fetch its block first. A hand that hovers at the
    partition, dips over it twice, or trembles back and forth across it while
    holding a block has made one trip.
    """
    trips: list[Trip] = []
    since = last_at_source = None
    fetching = False  # the fingertips have been down at the blocks since they were last over the target compartment
    for k in np.flatnonzero(side):
        if side[k] == SOURCE:
            fetching = fetching or bool(down[k])
            if not fetching:
                continue
            if trips and trips[-1].back is None:
                trips[-1].back = float(time[k])
            since = k if since is None else since
            last_at_source = k
        elif last_at_source is not None:
            # The plane was passed where the distance last changed sign on the way.
            passed = np.flatnonzero((lead[last_at_source:k] <= 0) & (lead[last_at_source + 1:k + 1] > 0))
            if len(passed):
                j = last_at_source + passed[-1]
                crossed = time[j] + (time[j + 1] - time[j]) * -lead[j] / (lead[j + 1] - lead[j])
            else:
                crossed = 0.5 * (time[last_at_source] + time[k])
            trips.append(Trip(float(time[since]), float(time[last_at_source]), float(crossed), bool(len(passed)),
                              float(time[k]), float(time[k]), float(lead[k])))
            since = last_at_source = None
            fetching = False
        elif trips and trips[-1].back is None:
            trips[-1].left_target, trips[-1].reach_m = float(time[k]), max(trips[-1].reach_m, float(lead[k]))
    return trips


def joined_up(place: np.ndarray) -> np.ndarray:
    """A hand's path (instants, points, 3) with the jumps removed that no movement led up to or followed.

    When a hand goes from being tracked by one camera to being tracked by two, its
    measured position can shift by centimeters from one sample to the next while
    the hand lies still: by 49 mm in the demo recording. A hand cannot set off and
    stop again within one sample. So a step of more than ``REACH_SLACK_M`` between
    two samples, with the hand within ``REACH_NOISE_M`` of where it was both before
    and after, is such a shift. Everything before it is moved along with it.
    """
    step = np.diff(place, axis=0)
    with missing_is_fine():
        size = np.linalg.norm(step, axis=-1).max(axis=1)
        steady = size <= REACH_NOISE_M
        shifted = np.zeros(len(size), dtype=bool)
        shifted[1:-1] = (size[1:-1] > REACH_SLACK_M) & steady[:-2] & steady[2:]
    shifts = np.where(shifted[:, None, None], step, 0.0)
    return place + np.concatenate([np.cumsum(shifts[::-1], axis=0)[::-1], np.zeros((1, *place.shape[1:]))])


def set_off(time: np.ndarray, away: np.ndarray, gone: int) -> tuple[float, float]:
    """The time span in which a hand left a place.

    ``away`` is its distance from the place at each instant (NaN when not tracked),
    and ``gone`` is the index of an instant by which it had left. The span starts
    at the last instant up to ``gone`` at which the hand was still there, to within
    the tracking noise. It ends at the first instant after that at which the hand
    was more than ``REACH_SLACK_M`` farther away than when it was nearest.
    """
    with missing_is_fine():
        nearest = np.nanmin(away[:gone + 1])
        there = int(np.flatnonzero(away[:gone + 1] <= nearest + REACH_NOISE_M)[-1])
        off = np.flatnonzero(away[there:gone + 1] > nearest + REACH_SLACK_M)
    return float(time[there]), float(time[there + off[0]] if len(off) else time[gone])


def rested_until(time: np.ndarray, place: np.ndarray, then: int) -> int | None:
    """The last sample before index ``then`` at which a hand had been lying still; None if it was never seen lying still.

    ``place`` is its path (instants, points, 3), palm first, NaN where it is not
    tracked. Lying still means that every point of the hand stayed within
    ``REACH_SLACK_M`` of its position at that sample for the ``REST_S`` before it,
    and that the hand was tracked for at least ``TRACKED_SHARE`` of that time.
    """
    tracked = np.isfinite(place).all(axis=(1, 2))
    for k in np.flatnonzero(tracked[:then])[::-1]:
        if time[k] - REST_S < time[0]:
            return None  # the recording does not go back far enough for any earlier rest either
        since = int(np.searchsorted(time, time[k] - REST_S))
        with missing_is_fine():
            if tracked[since:k + 1].mean() >= TRACKED_SHARE and np.nanmax(np.linalg.norm(place[since:k + 1] - place[k], axis=-1)) <= REACH_SLACK_M:
                return int(k)
    return None


def last_rest(time: np.ndarray, place: np.ndarray, then: int) -> tuple[float, float] | None:
    """When a hand left the place where it rested before what it did at index ``then``.

    Its last rest before ``then`` (``rested_until``) shows when it set off only if
    the hand was seen leaving it and was tracked from there to ``then`` (for at
    least ``TRACKED_SHARE`` of the samples). A hand that was out of sight in
    between may have rested again, unseen. The moment it left is read from the
    palm's distance to its median position during the rest, so that the first
    centimeters of setting off do not count as lying still (``REACH_NOISE_M`` is
    the palm's noise at rest). Returns the span in which it left, or None.
    """
    k = rested_until(time, place, then)
    if k is None:
        return None
    since = int(np.searchsorted(time, time[k] - REST_S))
    with missing_is_fine():
        away = np.linalg.norm(place[since:then + 1, 0] - np.nanmedian(place[since:k + 1, 0], axis=0), axis=-1)
        left = np.flatnonzero(away[k - since:] > REACH_SLACK_M)
    if not len(left) or np.isfinite(place[k:then + 1]).all(axis=(1, 2)).mean() < TRACKED_SHARE:
        return None
    return set_off(time[since:then + 1], away, k - since + int(left[0]))


def reach_began(time: np.ndarray, place: np.ndarray, then: int) -> tuple[float, float, bool]:
    """When the reach began that brought a hand to where it is at index ``then``.

    ``place`` is its path (instants, points, 3), palm first, NaN where it is not
    tracked. The palm is followed back from ``then`` to find the way it came. Going
    back, the way ends at a tracking gap longer than ``SPEED_OVER_S``, at a point
    where the palm was nearer to where it arrived than it was later on (by more
    than ``REACH_SLACK_M``), or ``REST_S`` before the end of its last rest
    (``rested_until``). Along that way a hand often shifts first, waits,
    or creeps closer. The reach itself is the movement in which it was fastest.
    That movement is traced back from its fastest instant to the last instant at
    which the speed was below ``ONSET_SHARE`` of the peak, or below the speed that
    the noise of a resting palm reads as. The hand set off from where it was then:
    between the last instant it was still there, to within that noise, and the
    first instant it was ``REACH_SLACK_M`` away.

    If the speed gives no answer (the hand never slowed that much on its way, or
    was never twice as fast as that noise reads), the reach began where the way
    did. If the hand was seen before that, it set off from where it turned: the
    point on its way farthest from where it arrived.

    Returns ``(earliest, latest, seen_setting_off)``. ``seen_setting_off`` is False
    if the hand was already on its way when it was first seen (after the last
    tracking gap, if there is one). Both instants are then that first one. If the
    palm was not tracked at all up to ``then``, both are the time of ``then``.
    """
    path = place[:, 0]
    seen = np.flatnonzero(np.isfinite(path[:then + 1]).all(axis=1))
    if not len(seen):
        return float(time[then]), float(time[then]), False
    lost = np.flatnonzero(np.diff(time[seen]) > SPEED_OVER_S)
    seen = seen[lost[-1] + 1:] if len(lost) else seen
    first_seen = seen[0]
    gap = np.linalg.norm(path[seen] - path[seen[-1]], axis=1)
    first = len(seen) - 1
    while first > 0 and gap[first - 1] >= gap[first:].max() - REACH_SLACK_M:
        first -= 1
    seen, gap = seen[first:], gap[first:]
    rested = rested_until(time, place, then)
    if rested is not None:
        since_rest = time[seen] >= time[rested] - REST_S
        seen, gap = seen[since_rest], gap[since_rest]
    half = max(1, int(round(SPEED_OVER_S / 2 / np.median(np.diff(time)))))
    speed = np.full(len(seen), np.nan)
    speed[half:-half] = np.linalg.norm(path[seen[2 * half:]] - path[seen[:-2 * half]], axis=1) / (time[seen[2 * half:]] - time[seen[:-2 * half]])
    noise = REACH_NOISE_M / SPEED_OVER_S
    if np.isfinite(speed).any() and np.nanmax(speed) >= 2 * noise:
        fastest = int(np.nanargmax(speed))
        slow = np.flatnonzero(speed[:fastest] < max(ONSET_SHARE * speed[fastest], noise))
        if len(slow):
            return *set_off(time, np.linalg.norm(path[:seen[fastest] + 1] - path[seen[slow[-1]]], axis=1), int(seen[fastest])), True
    if seen[0] == first_seen:
        return float(time[first_seen]), float(time[first_seen]), False
    return *set_off(time, np.linalg.norm(path[:then + 1] - path[seen[np.argmax(gap)]], axis=1), then), True


# ---------------------------------------------------------------------------
# Putting hand and blocks together
# ---------------------------------------------------------------------------


def pair_up(first: list[tuple[float, float]], second: list[tuple[float, float]]) -> dict[int, int]:
    """Pair the time spans of two lists one to one, those that overlap longest first.

    Returns ``{index in first: index in second}``. One block must not confirm two
    trips, and one trip must not claim two blocks.
    """
    overlaps = sorted(((min(a1, b1) - max(a0, b0), i, j) for i, (a0, a1) in enumerate(first) for j, (b0, b1) in enumerate(second)
                       if min(a1, b1) >= max(a0, b0)), reverse=True)
    pairs: dict[int, int] = {}
    for _, i, j in overlaps:
        if i not in pairs and j not in pairs.values():
            pairs[i] = j
    return pairs


def _seen(changes: list[Change], shows: Callable[[Change], bool], span: tuple[float, float], paired: Change | None) -> bool | None:
    """Whether a compartment showed a block arriving or leaving in a time span: True, False or None.

    True if a change that shows it was paired with the span. False if the
    compartment was read before and after and showed nothing. None if it was not
    read across the span, or if the change it showed belongs to another trip. In
    both cases the answer is unknown.
    """
    if paired is not None:
        return True
    across = [c for c in changes if c.start <= span[1] and c.end >= span[0]]
    return False if across and not any(shows(c) for c in across) else None


@dataclass
class Tracked:
    """A hand as followed through the recording: its track, its trips over the partition, and which hand it is if that is known."""

    track: Track
    trips: list[Trip]
    side: str | None
    index: int | None = None  # index in ``skeleton.hands`` of the tracker's hand it mostly is


def one_hand(first: Tracked, second: Tracked, time: np.ndarray, hands: list[Hand3D]) -> bool:
    """Whether two tracks can be one hand that the tracker lost and found again.

    They cannot if they are known to be a left and a right hand, if they are made
    of two of the tracker's ``hands`` that are plainly two people's
    (``different_people``), or if both were followed at once for longer than
    ``SLIP_S``. The distance between them at that time is not used, because one
    camera alone can place the same hand at two depths.
    """
    both = (first.track.source >= 0) & (second.track.source >= 0)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], both, [False]]).astype(np.int8)))
    together = max((float(time[b - 1] - time[a]) for a, b in zip(edges[::2], edges[1::2])), default=0.0)
    made_of = [set(hand.track.source[hand.track.source >= 0].tolist()) for hand in (first, second)]
    two_people = any(different_people(hands[a], hands[b]) for a in made_of[0] for b in made_of[1])
    return {first.side, second.side} != {"left", "right"} and together <= SLIP_S and not two_people


def _transfers(skeleton: Skeleton3D, hand: Tracked | None, others: list[Tracked], watched: Watched) -> list[Event]:
    """One event per carry: every trip of a hand over the partition that the box supports, and every block that
    arrived without one.

    ``hand`` is the hand that did the test, ``others`` every other hand at the box.
    A carry made by another hand is not counted, and its event says whether that
    hand was plainly another person's (``made_by``).
    """
    time = skeleton.time

    def why_not(tracker_hand: int) -> str:
        """Why a carry made by a hand other than the one doing the test is not counted. ``tracker_hand`` is the index
        in ``skeleton.hands`` of the tracker's hand that made it, or -1 where that is not known."""
        whose = made_by(skeleton, tracker_hand if tracker_hand >= 0 else None, hand.index if hand else None)
        return BY_ANOTHER_PERSON if whose == ANOTHER_PERSON else OTHER_HAND

    arrivals = [c for c in watched.changes[TARGET] if c.arrived]
    removals = [c for c in watched.changes[SOURCE] if c.taken]
    # The box has to support a trip. Fingertips are located only to within
    # centimeters (worse with one camera than with two), and a hand also passes beside
    # the box and high above it. A trip counts only if a block arrived with it, or
    # something was above the opening of the target compartment while the fingertips
    # were tracked there, or that opening could not be seen.
    made = [(who, trip) for who in ([hand] if hand else []) + others for trip in who.trips]
    with_a_block = pair_up([(trip.left_source, trip.left_target) for _, trip in made], [(c.start, c.end) for c in arrivals])
    looks, above, in_view = np.array(watched.times), np.array(watched.above[TARGET]), np.array(watched.states[TARGET]) != UNKNOWN
    made = [(who, trip) for n, (who, trip) in enumerate(made)
            if n in with_a_block or reached_over(looks, above, in_view, trip.over_target, trip.left_target) is not False]
    over_target = [(trip.left_source, trip.left_target) for _, trip in made]
    over_source = [(trip.since, trip.over_target) for _, trip in made]
    arrived = pair_up(over_target, [(c.start, c.end) for c in arrivals])
    taken = pair_up(over_source, [(c.start, c.end) for c in removals])

    events = []
    for n, (who, trip) in enumerate(made):
        block = arrivals[arrived[n]] if n in arrived else None
        saw_arrive = _seen(watched.changes[TARGET], lambda c: c.arrived, over_target[n], block)
        saw_taken = _seen(watched.changes[SOURCE], lambda c: c.taken, over_source[n], removals[taken[n]] if n in taken else None)
        # A block seen to arrive confirms the carry. A block missing from the heap is
        # weaker: the heap changes at nearly every visit (at 44 of 45 in the demo
        # recording), whether a block is taken or only stirred. It confirms the
        # carry only when the target compartment could not be read, and never
        # when that compartment was read and did not change.
        confirmed = saw_arrive or (saw_arrive is None and saw_taken)
        evidence = {"counted": who is hand, "hand_crossed": True, "block_arrived": saw_arrive, "block_taken": saw_taken,
                    "past_partition_mm": round(1000.0 * trip.reach_m), "returned_s": None if trip.back is None else round(trip.back, 3),
                    "landed_at": None if block is None else block.rose_at,
                    # Which of the tracker's hands the fingertips over the target compartment were taken from.
                    "tracker_hand": int(who.track.source[np.searchsorted(time, trip.over_target)]),
                    "timed_by": "fingertips passing the partition" if trip.crossing_seen else "middle of the time the fingertips were not tracked"}
        if who is not hand:
            evidence["why_not_counted"] = why_not(evidence["tracker_hand"])
        events.append(Event("transfer", round(trip.crossed, 3), round(trip.left_source, 3), round(trip.over_target, 3), SITE[TARGET],
                            CONFIRMED if confirmed else SINGLE, who.side, evidence))

    with missing_is_fine():
        no_arm_at_source = (np.array(watched.above[SOURCE]) < MIN_ARM_M2)[_nearest_look(time, watched)]

    def stayed_away(who: Tracked, trip: Trip) -> bool:
        """Whether a hand is known not to have been back over the blocks between its first and its last sighting over the
        target compartment on a trip. That holds if at every instant it was either tracked somewhere else, or not
        tracked while the source compartment was seen with no arm over it."""
        during = (time >= trip.over_target) & (time <= trip.left_target)
        tracked = np.isfinite(who.track.lead[during])
        return bool(np.where(tracked, who.track.side[during] != SOURCE, no_arm_at_source[during]).all())

    lead = hand.track.lead if hand else np.full(len(time), np.nan)
    for n, block in enumerate(arrivals):
        if n in arrived.values() or any(trip.left_source <= block.end and trip.left_target >= block.start and stayed_away(who, trip) for who, trip in made):
            # Paired with a trip, or seen during a trip that already has its block. A
            # hand that dips into the compartment twice, or lets go of two blocks,
            # has made one carry.
            continue
        during = (time >= block.start) & (time <= block.end)
        # Whether the hand was tracked for at least ``TRACKED_SHARE`` of the span and its fingertips stayed on the source side.
        stayed = bool(during.any() and np.isfinite(lead[during]).mean() >= TRACKED_SHARE and np.nanmax(lead[during]) <= -SIDE_MARGIN_M)
        over_it = [other for other in others if (other.track.side[during] == TARGET).any()]
        evidence = {"hand_crossed": None, "block_arrived": True, "reached_into": block.by_an_arm, "landed_at": block.rose_at,
                    "timed_by": "something reaching into the compartment" if block.reached_at is not None else "middle of the span"}
        when = block.reached_at if block.reached_at is not None else 0.5 * (block.start + block.end)
        if over_it or (stayed and block.by_an_arm):
            # Another hand was over the compartment, though it had not come from over
            # the blocks, or an arm reached into it while the hand doing the test
            # was seen to stay with the blocks.
            source = int(over_it[0].track.source[during & (over_it[0].track.side == TARGET)][0]) if over_it else -1
            events.append(Event("transfer", round(when, 3), round(block.start, 3), round(block.end, 3), SITE[TARGET], SINGLE,
                                over_it[0].side if over_it else None,
                                {**evidence, "tracker_hand": source, "counted": False, "why_not_counted": why_not(source)}))
        elif stayed:
            # Nothing reached in, and the fingertips stayed on the source side: the block was tossed.
            events.append(Event("transfer", round(when, 3), round(block.start, 3), round(block.end, 3), SITE[TARGET], CONFIRMED,
                                hand.side, {**evidence, "counted": False, "hand_crossed": False, "why_not_counted": NO_CROSSING}))
        else:
            # How the block got there was not seen. A toss needs no arm over the
            # compartment, so the block is not counted if the compartment was in
            # view the whole time and no arm reached in. It is counted if an arm
            # was seen, and also if the compartment was out of sight for part of
            # the time, because a carry is then the most likely explanation.
            evidence["counted"] = block.by_an_arm is not False
            if not evidence["counted"]:
                evidence["why_not_counted"] = NOTHING_REACHED_IN
            events.append(Event("transfer", round(when, 3), round(block.start, 3), round(block.end, 3), SITE[TARGET],
                                SINGLE if block.by_an_arm else INFERRED, None, evidence, [NOT_SEEN_CROSSING]))
    return sorted(events, key=lambda e: e.time)


def back_at_the_blocks(time: np.ndarray, hand: Tracked, others: list[Tracked], watched: Watched) -> np.ndarray:
    """The instants at which the box shows that an untracked hand is back at the blocks.

    An arm over the opening of the source compartment, while the opening of the
    target compartment is seen clear and no other tracked hand is over the blocks,
    is the arm of the hand that does the test. The position of its fingertips is
    not known then, but the hand is back with the blocks, so what it is next seen
    doing over the target compartment is a new trip. (Hand trackers lose a hand
    most easily where it is buried in the heap.)

    The box is used in place of the hand only where the hand was not tracked within
    one look's step on either side. A look and the nearest sample of the hand need
    not be from the same instant, and while a hand passes the partition its forearm
    is over one opening and its fingertips over the other. Each instant uses the
    first look at or after it, so that the hand is never placed at the blocks later
    than a look showed it there.
    """
    with missing_is_fine():
        arm = (np.array(watched.above[SOURCE]) >= MIN_ARM_M2) & (np.array(watched.above[TARGET]) < MIN_REACH_M2)
    theirs = np.any([other.track.side == SOURCE for other in others], axis=0) if others else np.zeros(len(time), dtype=bool)
    reach = max(1, int(round(READ_STEP_S / np.median(np.diff(time)))))
    lost = np.convolve(np.isfinite(hand.track.lead), np.ones(2 * reach + 1), mode="same") == 0
    return lost & arm[np.minimum(np.searchsorted(watched.times, time), len(watched.times) - 1)] & ~theirs


def _hands_at_the_box(skeleton: Skeleton3D, tracks: list[Track], watched: Watched, review: dict,
                      timed: tuple[float, float] | None) -> tuple[Tracked | None, list[Tracked]]:
    """The hand that did the test, and the other hands that were over the box.

    When the tracker loses a hand and cannot clearly find it again, it reports two
    hands. The tracker's hands that came over the box are therefore merged: two of
    them are one hand unless something shows they are two (``one_hand``). Without
    merging, the carries the tracker gave to another piece of the working hand
    would be missing from the count. The tracker's hands are not cut where they
    jump between two samples before they are merged: a fast reach at a low frame
    rate looks like such a jump.

    The hand that did the test is the one that made the trips over the partition in
    the timed part (``timed``, from and to), or in the whole recording if that is
    None. It is chosen among the hands of the side the clinician named that made any
    trips there, or else among all hands. (A hand labeled as that side which made
    no trips is far more likely the other hand resting, labeled with the wrong side,
    than a tested hand that did nothing while the other did the test.) Hands are
    ranked by their trips, then by how far their fingertips ranged across the
    partition while over the box, first in the timed part and then over the whole
    recording. They are never ranked by how much they moved in total: a hand
    resting on the box moves a little all the time and goes nowhere. The hand's side
    is the one the tracker assigns to the hand that most of its trips there come from.
    If no hand made a trip or moved its fingertips across the partition while over
    the box, no hand did the test and None is returned for it.

    The trips of that hand are then computed again, with the box showing where the
    hand was back at the blocks while it was not tracked (``back_at_the_blocks``).
    A carry that another hand seems to make while the hand doing the test is on a
    trip of its own is that same carry seen twice, and is left out.
    """
    time = skeleton.time
    sides = [hand.side if hand.side in ("left", "right") else None for hand in skeleton.hands]

    def tracked(track: Track, side: str | None) -> Tracked:
        return Tracked(track, excursions(time, track.side, track.lead, track.down), side)

    def rank(hand: Tracked, within: tuple[float, float] | None = None) -> tuple[int, float]:
        """The hand's trips and how far its fingertips ranged across the partition while over the box, in ``within``
        (from, to) or in the whole recording."""
        there = np.ones(len(time), dtype=bool) if within is None else (time >= within[0]) & (time <= within[1])
        over_box = hand.track.lead[(hand.track.side != 0) & there]
        trips = sum(1 for trip in hand.trips if within is None or within[0] <= trip.crossed <= within[1])
        return trips, float(over_box.max() - over_box.min()) if len(over_box) else 0.0

    hands: list[Tracked] = []
    for part in sorted((tracked(track, side) for track, side in zip(tracks, sides) if track.side.any()), key=rank, reverse=True):
        home = next((n for n, hand in enumerate(hands) if one_hand(hand, part, time, skeleton.hands)), None)
        if home is None:
            hands.append(part)
        else:
            # Pieces of one hand are never a left and a right, so if either piece has a known side, it applies to the merged hand.
            hands[home] = tracked(as_one([hands[home].track, part.track]), hands[home].side or part.side)
    named = [hand for hand in hands if review.get("hand") and hand.side == review["hand"] and rank(hand, timed)[0]]
    main = max(named or hands, key=lambda hand: (*rank(hand, timed), *rank(hand)), default=None)
    if main is None or rank(main) == (0, 0.0):
        return None, hands
    others = [hand for hand in hands if hand is not main]
    back = back_at_the_blocks(time, main, others, watched)
    main = replace(main, trips=excursions(time, np.where(back, SOURCE, main.track.side), main.track.lead, main.track.down | back))
    others = [replace(hand, trips=[trip for trip in hand.trips if not any(trip.left_source <= own.left_target and trip.left_target >= own.left_source for own in main.trips)])
              for hand in others]
    index = tracker_hand(main, time, timed)
    return replace(main, side=main.side if index is None else sides[index], index=index), others


def tracker_hand(hand: Tracked, time: np.ndarray, timed: tuple[float, float] | None) -> int | None:
    """Which of the tracker's hands a hand mostly is, as an index into ``skeleton.hands``.

    It is the tracker's hand that most of its trips in the timed part are taken
    from, at the instant each trip arrives over the target compartment. ``timed``
    is (from, to); all trips are used if it is None or contains none of them. For
    a hand that made no trip, it is the tracker's hand that most of its instants
    over the box are taken from. None if the hand was not followed at any of those
    instants.
    """
    trips = [trip for trip in hand.trips if timed is None or timed[0] <= trip.crossed <= timed[1]] or hand.trips
    at = np.searchsorted(time, [trip.over_target for trip in trips]) if trips else np.flatnonzero(hand.track.side)
    source = hand.track.source[at]
    return int(np.bincount(source[source >= 0]).argmax()) if (source >= 0).any() else None


@dataclass
class Start:
    """When the test began, as far as the recording shows."""

    time: float
    span: tuple[float, float]  # the instants between which it began
    rule: str  # what it was taken from
    doubt: str | None = None  # why the true start may be earlier than the one given, by an unknown amount
    stirred: float | None = None  # when the hand left the place where it had rested, if that was before it reached out


def _start_of_test(time: np.ndarray, hand: Tracked | None, carries: list[Event], watched: Watched, since: float) -> Start | None:
    """When an attempt at the test began; None if nothing reached for the blocks.

    ``carries`` are the counted carries of the attempt; ``since`` is when the blocks
    were put back before it, if they were.

    The start is the beginning of the reach that fetched the first block carried
    over. The compartment holding the blocks shows when an arm arrived to reach in
    for that block. The hand, followed back from there, shows when that reach
    began: from its speed (``reach_began``) or, if it was already on its way when
    its track there begins, from when it left a resting place before that
    (``last_rest``). If the hand was not tracked on its way, only the arrival of
    the arm is available. An arm that was over the blocks from the first look on,
    such as that of a hand held over them, has no arrival. That hand is followed
    back from where it left the blocks with the first block to where it had rested.
    """
    first = carries[0] if carries else None
    looks = np.array(watched.times)
    # The visit to the blocks from which the first carry set out. If that carry is known only by its block, or there is no carry, the first visit of all.
    came = reached_in(looks[looks >= since], np.array(watched.above[SOURCE])[looks >= since],
                      first.earliest if first is not None and first.evidence["hand_crossed"] else None)
    if came is None and first is None:
        return None
    if hand is not None:
        then = min(int(np.searchsorted(time, first.earliest if came is None else came[1])), len(time) - 1)
        path = joined_up(hand.track.place[:then + 1])
        path[time[:then + 1] < since] = np.nan  # what the hand did before the blocks were put back belongs to the attempt before
        seen_coming = came is not None and bool(np.isfinite(path[time[:then + 1] >= came[0], 0]).any())
        reach = "when the hand set off for its first reach into the compartment holding the blocks"
        if seen_coming:
            earliest, latest, seen_setting_off = reach_began(time, path, then)
            if seen_setting_off:
                before = last_rest(time, path, int(np.searchsorted(time, earliest)))
                return Start(round(0.5 * (earliest + latest), 3), (round(earliest, 3), round(latest, 3)), reach,
                             stirred=None if before is None else round(0.5 * (before[0] + before[1]), 3))
        if seen_coming or came is None:
            left = last_rest(time, path, then)
            if left is not None:
                return Start(round(0.5 * (left[0] + left[1]), 3), (round(left[0], 3), round(left[1], 3)),
                             "when the hand left the place where it had been resting, to fetch the first block")
        if seen_coming:
            return Start(round(earliest, 3), (round(earliest, 3), round(latest, 3)), reach + " (it was already on its way when it came into view)")
    if came is None:
        # No arm was seen arriving over the blocks, because one was there from the
        # first look on or because the cameras do not see over them, and the hand
        # was never seen at rest. How the test began is not known.
        followed = np.flatnonzero(np.isfinite(hand.track.lead)) if hand is not None else []
        later = looks[looks >= since]
        t = round(float(time[followed[0]] if len(followed) else later[0] if len(later) else since), 3)
        return Start(t, (t, t), "when the hand was first seen at the box (the beginning of its first reach was not seen)",
                     "The first reach for the blocks was not seen from its beginning, so the test may have begun before the start taken here and "
                     "blocks carried earlier would be missing from the count.")
    return Start(round(came[1], 3), (round(came[0], 3), round(came[1], 3)),
                 "when an arm came to reach into the compartment holding the blocks (the hand was not tracked on its way there)")


def split_attempts(carries: list[Event], emptied_at: list[float]) -> list[list[Event]]:
    """Divide the counted carries, in time order, into attempts at the test.

    A new attempt begins with the first carry after the target compartment was
    emptied: the blocks were put back for another go, as they are after a
    demonstration or a practice run.
    """
    attempts: list[list[Event]] = []
    for carry in carries:
        if not attempts or any(attempts[-1][-1].time < t <= carry.time for t in emptied_at):
            attempts.append([])
        attempts[-1].append(carry)
    return attempts


def analyze(scene: TableScene, skeleton: Skeleton3D, apparatus: dict, review: dict, rules: dict | None = None) -> TaskResult:
    """Read the test off the recording.

    ``rules`` holds the clinic's settings for its tests. ``"bbt_seconds"`` is the
    length of this test, and defaults to ``TEST_S``.
    """
    test_s = float((rules or {}).get("bbt_seconds", TEST_S))
    box = Box.from_dict(apparatus)
    watched = watch(scene, skeleton, box)
    time = skeleton.time
    tracks = [follow(tracked, index, time, watched.placements) for index, tracked in enumerate(skeleton.hands)]
    recorded_until = _time_span(scene)[1]
    emptied = [c.end for c in watched.changes[TARGET] if c.emptied]
    said_start, said_end = review.get("trial_start_s"), review.get("trial_end_s")

    def read(timed: tuple[float, float] | None) -> tuple[Tracked | None, list[Event], list[list[Event]], list[float], list[Start | None]]:
        """The hand that did the test, ranked in the timed part ``timed`` (``_hands_at_the_box``); every carry; the
        attempts at the test; when the blocks were put back before each attempt; and each attempt's first reach. The
        last attempt is the one scored. What came before it, and was cleared away, was a demonstration or a practice run."""
        hand, others = _hands_at_the_box(skeleton, tracks, watched, review, timed)
        events = _transfers(skeleton, hand, others, watched)
        attempts = split_attempts([e for e in events if e.evidence["counted"]], emptied) or [[]]
        began = [max((t for t in emptied if attempt and t <= attempt[0].time), default=-np.inf) for attempt in attempts]
        return hand, events, attempts, began, [_start_of_test(time, hand, attempt, watched, since) for attempt, since in zip(attempts, began)]

    def timed_from(start: float) -> tuple[float, float]:
        return start, float(said_end) if said_end is not None else start + test_s

    # The hand that did the test is the one that did the most in the timed part. The
    # timed part is the one the clinician set, or else the one found using the hand
    # that did the most in the whole recording. This lets a clinician move the start
    # and end onto the patient's test and have the patient's carries counted, even when
    # an examiner demonstrated more of the test than the patient did.
    if said_start is not None:
        hand, events, attempts, began, starts = read(timed_from(float(said_start)))
    else:
        hand, events, attempts, began, starts = read(None)
        if starts[-1] is not None:
            hand, events, attempts, began, starts = read(timed_from(starts[-1].time))
    counted = [e for e in events if e.evidence["counted"]]
    # All counted carries are by the hand that did the test, so that hand made every attempt.
    working = None if hand is None else hand.index
    by = made_by(skeleton, working, working)
    earlier = []
    for attempt, start, until in zip(attempts[:-1], starts[:-1], began[1:]):
        carried = sum(1 for e in attempt if start is None or start.time <= e.time <= start.time + test_s)
        earlier.append({"start": None if start is None else start.time, "end": round(until, 3) if start is None else round(min(start.time + test_s, until), 3),
                        "status": "stopped early" if start is None or start.time + test_s > until else "completed",
                        "progress": f"{carried} blocks carried before the blocks were put back", "by": by})

    trial = Trial(None, None, end_rule=f"{test_s:g} seconds after the start")
    found = starts[-1]
    if found is not None:
        trial.start, trial.start_span, trial.start_rule = found.time, found.span, found.rule
    if said_start is not None:
        trial.start, trial.start_source, found = float(said_start), "clinician", None
        trial.start_span, trial.start_rule = (trial.start, trial.start), "set by the clinician"
    if trial.start is not None:
        trial.end = round(trial.start + test_s, 3)
        trial.end_span = (round(trial.start_span[0] + test_s, 3), round(trial.start_span[1] + test_s, 3))
    if said_end is not None:
        trial.end, trial.end_source = float(said_end), "clinician"
        trial.end_span, trial.end_rule = (trial.end, trial.end), "set by the clinician"

    in_window = [e for e in events if trial.start is not None and trial.start <= e.time <= trial.end]
    scored = [e for e in in_window if e.evidence["counted"]]
    if trial.start is None or trial.end <= trial.start:
        trial.status = "not found"
    else:
        # An end less than ``READ_STEP_S`` after the last frame counts as inside the
        # recording. That covers an end set at the very end of the timeline.
        trial.status = "completed" if trial.end < recorded_until + READ_STEP_S else "recording ended"
        trial.progress = f"{len(scored)} blocks carried in the {trial.end - trial.start:g} seconds" if trial.status == "completed" \
            else f"{len(scored)} blocks carried in the {recorded_until - trial.start:.1f} seconds before the recording ended"

    notes, remarks = _notes(skeleton, apparatus, watched, in_window if trial.start is not None else events, hand, trial)
    if earlier and trial.start_source != "clinician":
        remarks.append(f"The recording holds {len(attempts)} attempts at the test, with the blocks put back in between; attempt {len(attempts)} is the one reported.")
    elif earlier:
        remarks.append(f"The recording holds {len(attempts)} attempts at the test, with the blocks put back in between.")
    # If the hand taken as the patient's may be another person's, the score and every count of its carries depend on that.
    who = who_did_the_test(skeleton, working, {e.evidence["tracker_hand"] for e in events if e.evidence.get("tracker_hand", -1) >= 0}, "box")
    outcome = bears_on(_outcome(trial, scored, found, recorded_until, len(scene.serials), _unobserved(time, hand, watched, trial)), who)
    # The count of carries in the whole recording needs no assumed start. It is
    # measured if every carry was shown by both the hand and the blocks.
    one_kind = sum(1 for e in counted if e.confidence != CONFIRMED)
    alone = f"{one_kind} of the {len(counted)} carries {'was' if one_kind == 1 else 'were'} shown by the hand or by the blocks alone, not by both."
    counts = {"transfers_in_recording": Value(float(len(counted)), "blocks", ESTIMATED, [alone]) if one_kind else Value(float(len(counted)), "blocks")}
    if trial.status == "not found":
        # The other two counts cover the timed part, like the score. If there is no timed part, the score gives the reason.
        counts |= {key: Value(None, "blocks", UNAVAILABLE, list(outcome.reasons)) for key in ("fingertips_did_not_cross", "single_channel")}
    else:
        counts["fingertips_did_not_cross"] = Value(float(sum(1 for e in in_window if e.evidence.get("why_not_counted") == NO_CROSSING)), "blocks")
        counts["single_channel"] = Value(float(sum(1 for e in scored if e.confidence != CONFIRMED)), "blocks")
    counts = {key: bears_on(value, who) for key, value in counts.items()}
    # The score is named after the time it was counted over. A count over a window the
    # clinician made shorter or longer than the test is a different score. Comparisons
    # group recordings by this name, so they keep it apart from counts over the whole
    # test. An end set within ``READ_STEP_S`` of the rule's end is treated as the
    # rule's end.
    counted_s = test_s if trial.status == "not found" or abs(trial.end - trial.start - test_s) < READ_STEP_S else round(trial.end - trial.start, 1)
    # A carry before the start or after the end of the timed part is listed for the
    # clinician but is not an item of the score, and its event says why.
    if trial.status != "not found":
        for event in counted:
            if not trial.start <= event.time <= trial.end:
                event.evidence["counted"] = False
                event.evidence["why_not_counted"] = BEFORE_START if event.time < trial.start else AFTER_END
    side = review.get("hand") or (hand.side if hand else None)
    described = dict(apparatus)
    if watched.placements:
        # The position at which the box was first read. It differs from where the box
        # was located if the box was pushed before the reading began.
        described.update(watched.placements[0][2].to_dict(), display=_display(watched.placements[0][2]))
    # Where the box was, and from when until when (None means from the first frame, or to the last).
    described["placements"] = [{"from_s": None if np.isinf(since) else round(since, 3), "until_s": None if np.isinf(until) else round(until, 3),
                                **placed.to_dict()} for since, until, placed in watched.placements]
    return TaskResult(
        task=TASK, apparatus=described, events=events, trial=trial, outcome_label=f"Blocks in {counted_s:g} s", outcome=outcome, counts=counts,
        working_hand=side if side in ("left", "right") else None, working_hand_index=None if hand is None else hand.index, notes=notes,
        remarks=remarks, checks=[check(who, ASK_WHO)] if who else [],
        site_states={SITE[s]: run_lengths(np.array(watched.times), np.array(watched.states[s]), READ_STEP_S) for s in (SOURCE, TARGET)},
        attempts=[] if trial.start is None else earlier + [{"start": trial.start, "end": trial.end, "status": trial.status, "progress": trial.progress, "by": by}],
    )


def _unobserved(time: np.ndarray, hand: Tracked | None, watched: Watched, trial: Trial) -> tuple[float, float, float]:
    """How much of the timed part went unobserved, in seconds, in three categories that do not overlap.

    Time for which the box could not be made out; time for which the recording
    holds no frame of it; and, of the rest, time for which no fingertip of the hand
    that did the test could be located (``_well_tracked``).
    """
    if trial.start is None:
        return 0.0, 0.0, 0.0
    lost = np.any([(time >= since) & (time < until) for since, until in watched.lost], axis=0) if watched.lost else np.zeros(len(time), dtype=bool)
    no_frame = np.array(watched.unrecorded)[_nearest_look(time, watched)] & ~lost
    untracked = np.isnan(hand.track.lead) & ~lost & ~no_frame if hand else np.zeros(len(time), dtype=bool)
    timed, step = (time >= trial.start) & (time < trial.end), float(np.median(np.diff(time)))
    return tuple(float((timed & which).sum()) * step for which in (lost, no_frame, untracked))


def _outcome(trial: Trial, scored: list[Event], found: Start | None, recorded_until: float, cameras: int,
             unobserved: tuple[float, float, float]) -> Value:
    """The score, with its status and the reasons for that status.

    ``found`` is the start as the recording showed it, or None if the clinician set
    it or there is none. ``unobserved`` is the result of ``_unobserved``. A timed
    part that the clinician made shorter or longer than the test is trusted like
    any other: the score is named after its length, and comparisons keep it apart.

    Each doubt is a pair: the best status the count can still have, and the reason.
    The app shows only the first reason of an unreliable count, so the reasons are
    given worst first.
    """
    if trial.start is None:
        return Value.missing("blocks", "Nothing was seen reaching for the blocks, so no start of the test was found.")
    if trial.end <= trial.start:
        return Value.missing("blocks", "The end set for the timed part lies before its start.")
    lost_s, no_frame_s, untracked_s = unobserved
    doubts: list[tuple[str, str]] = []
    if found is not None and found.doubt is not None:
        doubts.append((UNRELIABLE, found.doubt))
    elif found is not None:
        doubts.append((ESTIMATED, "The start is taken from the first reach for the blocks; the spoken start signal is not in the recording."))
        # If the test is timed from when the hand first left its resting place, the timed part ends that much earlier.
        late = 0 if found.stirred is None or trial.end_source == "clinician" else sum(1 for e in scored if e.time > trial.end - (trial.start - found.stirred))
        if late:
            doubts.append((ESTIMATED, f"The hand had left its resting place {trial.start - found.stirred:.1f} s before it reached out. If the test "
                                      f"began then, {late} of the counted carries came after its end and the count is {len(scored) - late}."))
    # How many carries the count can be missing because of unobserved time depends on
    # the patient's own pace. If not even one more carry fits into that time, the
    # count is nearly complete.
    pace = float(np.median(np.diff([e.time for e in scored]))) if len(scored) >= 3 else 0.0
    if trial.status == "recording ended":
        missing = trial.end - recorded_until
        doubts.append((ESTIMATED if missing <= pace else UNRELIABLE, f"The recording ends {missing:.1f} s before the timed part is over; the count "
                                                                    f"covers the {recorded_until - trial.start:.1f} s that were recorded."))
    hand_only = [e for e in scored if e.evidence["hand_crossed"] and e.confidence != CONFIRMED]
    if hand_only:
        # Each crossing is assumed to have carried a block, and the reason says so.
        unread = sum(1 for e in hand_only if e.evidence["block_arrived"] is None)
        why = "a block that comes to lie where the cameras do not see leaves no trace."
        if unread:
            why = ("the compartment could not be read at the time." if unread == len(hand_only) else
                   f"{unread} {'time' if unread == 1 else 'times'} the compartment could not be read, and {why}")
        doubts.append((ESTIMATED, f"For {len(hand_only)} of the {len(scored)} carries the hand was seen crossing the partition but no block was seen "
                                  f"to arrive: {why}"))
    blocks_only = [e for e in scored if e.evidence["hand_crossed"] is None]
    if blocks_only:
        # A count based mostly on blocks, with no hand track to check the fingertips against, is unreliable.
        unseen = sum(1 for e in blocks_only if e.evidence["reached_into"] is None)
        assumed = "assumed, as the compartment was out of sight at the time."
        one = len(blocks_only) == 1
        doubts.append((UNRELIABLE if 2 * len(blocks_only) > len(scored) else ESTIMATED,
                       f"{len(blocks_only)} of the {len(scored)} carries {'is a block' if one else 'are blocks'} that arrived without the hand being seen "
                       f"to carry {'it' if one else 'them'} over; that the fingertips crossed the partition is "
                       + (assumed if unseen == len(blocks_only) else "taken from an arm reaching into the compartment"
                          + (f", or, for {unseen} of them, {assumed}" if unseen else "."))))
    if untracked_s >= WORTH_SAYING_S:
        # This is about the fingertips. The quality panel reports how long the palm was
        # tracked, and the fingertips can be lost while the palm is not.
        doubts.append((ESTIMATED, f"The fingertips could not be located to within {MAX_JOINT_ERROR_MM:g} mm for {untracked_s:.0f} s of the timed part; "
                                  "a carry made then is counted only if its block was seen to arrive."))
    # Time without frames and time without the box are added together to set the status.
    unseen_box = ESTIMATED if lost_s + no_frame_s <= pace else UNRELIABLE
    if no_frame_s >= WORTH_SAYING_S:
        doubts.append((unseen_box, f"The recording holds no frames for {no_frame_s:.1f} s of the timed part; a carry made in such a gap from beginning "
                                   "to end is missing from the count unless its block was seen to have arrived."))
    if lost_s > 0:
        doubts.append((unseen_box, f"The box was moved or could not be made out for {lost_s:.1f} s of the timed part; a carry made then is missing "
                                   "from the count."))
    if cameras < 2 and not doubts:
        # The quality panel already reports that only one camera was used for the
        # recording (results.quality_panel). The count repeats it only if nothing else
        # keeps it from being measured.
        doubts.append((ESTIMATED, ONE_CAMERA))
    doubts.sort(key=lambda doubt: STATUS_ORDER.index(doubt[0]), reverse=True)
    return Value(float(len(scored)), "blocks", worst(MEASURED, *(status for status, _ in doubts)), [reason for _, reason in doubts])


def _notes(skeleton: Skeleton3D, apparatus: dict, watched: Watched, events: list[Event], hand: Tracked | None,
           trial: Trial) -> tuple[list[str], list[str]]:
    """Plain sentences about this reading, in addition to the reasons given with the score.
    Notes are about what can change the score; remarks are about what cannot.

    ``events`` are those of the timed part, or all if there is none; ``hand`` is the
    hand that did the test. Carries left out by the rules of the test (made by another
    hand, a block thrown over) are remarks: the score has already left them out.
    """
    notes, remarks = [], []
    if not apparatus.get("source_known", True):
        notes.append("No camera could see into either compartment at the start, so it could not be told which one held the blocks. "
                     "If the direction was taken the wrong way round, the count may be off by one.")
    if watched.times and FREE not in watched.states[TARGET]:
        # Carries are then confirmed by blocks gone from the other compartment, if that one can be read.
        notes.append("Neither compartment could be read at any time, so no block was seen leaving or arriving." if FREE not in watched.states[SOURCE]
                     else "The compartment receiving the blocks could not be read at any time, so no block was seen arriving there.")
    for (_, until, old), (since, _, new) in zip(watched.placements[:-1], watched.placements[1:]):
        # A box measured again within the tolerance of where it was has not moved.
        if displacement(new, old) > MOVE_TOLERANCE_M:
            notes.append(f"The box was moved by about {100 * displacement(new, old):.0f} cm at around {until:.0f} s. The partition and compartments "
                         "are taken at their new place from " + (f"{since:.0f} s on; nothing could be read in between."
                                                                 if since - until >= WORTH_SAYING_S else "then on."))
    if watched.lost and (not watched.placements or watched.lost[-1][0] >= watched.placements[-1][1]):
        gone_from = watched.placements[-1][1] if watched.placements else watched.lost[0][0]
        if trial.end is None or gone_from < trial.end:  # a box taken away after the test does not affect it
            notes.append(f"From {gone_from:.0f} s on the box could not be made out, so nothing after that could be counted.")
    if watched.placements and watched.placements[0][0] - watched.times[0] >= WORTH_SAYING_S:
        notes.append(f"The box could not be made out until {watched.placements[0][0]:.0f} s into the recording.")
    if not skeleton.hands:
        notes.append("No hand was tracked in this recording, so the count rests on the blocks alone.")
    elif hand is None:
        notes.append("No tracked hand was seen over the box.")
    taken_from = [e.evidence["tracker_hand"] for e in events if e.evidence["counted"] and e.evidence["hand_crossed"]]
    if hand is not None and taken_from.count(hand.index) < TRACKED_SHARE * len(taken_from):
        remarks.append(f"The hand tracker followed the hand that did the test as {len(set(taken_from))} separate hands. The count takes them together; "
                       f"the movement measures follow one of them, which made {taken_from.count(hand.index)} of the {len(taken_from)} carries.")
    why = [e.evidence.get("why_not_counted") for e in events]
    others = why.count(OTHER_HAND)
    if others:
        remarks.append(f"{others} {'carry was' if others == 1 else 'carries were'} made by another hand than the one doing the test: listed, not counted.")
    someone = why.count(BY_ANOTHER_PERSON)
    if someone:
        remarks.append(f"{someone} {'carry was' if someone == 1 else 'carries were'} made by another person's hand, plainly larger or smaller than "
                       "the one doing the test: listed, not counted.")
    tossed = why.count(NO_CROSSING)
    if tossed:
        remarks.append(f"{tossed} {'block' if tossed == 1 else 'blocks'} came over the partition while the fingertips stayed on the side of the "
                       "blocks. By the rules of the test these are not counted.")
    # These blocks are left out because nothing was seen carrying them. If one was in fact an unseen carry, it is missing from the count.
    left_out = why.count(NOTHING_REACHED_IN)
    if left_out:
        notes.append(f"{left_out} {'block' if left_out == 1 else 'blocks'} arrived in the other compartment with nothing seen reaching in and no hand seen "
                     f"to carry {'it' if left_out == 1 else 'them'} over: listed, not counted.")
    return notes, remarks
