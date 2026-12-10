"""The Box and Blocks detector, on made-up tables for which the right answer is known.

A made-up table is the height map two depth cameras would produce of a box with a
partition, blocks that appear and disappear at set times, and a hand that follows a
scripted path. The hand's 3D track comes from the same path, so what the cameras
would see of the arm over the box agrees with what the hand tracker would report, as
in a real recording. The geometry of the box is reimplemented here instead of taken
from the detector, so the ground truth does not depend on the code under test.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from types import SimpleNamespace

import numpy as np
import pytest

from ue_assess.model import CONFIRMED, ESTIMATED, INFERRED, MEASURED, SINGLE, UNRELIABLE, Value
from ue_assess.pose.fuse import MISSING, TWO_VIEWS, Hand3D, Skeleton3D
from ue_assess.pose.hand_models import FINGERTIPS, WRIST
from ue_assess.tasks import BY_ANOTHER_PERSON, bbt
from ue_assess.tasks.scene import Region, TableScene

CELL = bbt.CELL_M
RATE = 60.0  # samples of the hand track per second
BLOCK = 0.025  # edge of a block
PALM_LENGTH = 0.08  # wrist to knuckles of the made-up hands
TABLE = Region(0.10, -0.35, 0.90, 0.45)  # the part of the table the cameras look at


# ---------------------------------------------------------------------------
# A made-up table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MadeUpBox:
    """A box as it stands on the table. ``u`` runs from the end holding the blocks to the other end."""

    center: tuple[float, float] = (0.50, 0.05)
    angle: float = np.radians(35.0)
    length: float = 0.52  # between the middles of the end walls
    width: float = 0.26
    wall: float = 0.085
    thickness: float = 0.012
    floor: float = 0.012
    partition: float = 0.19  # height of its top; None for a box without one
    heap: float = 0.04  # depth of the blocks in the source compartment

    def frame(self, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dx, dy = x - self.center[0], y - self.center[1]
        return dx * np.cos(self.angle) + dy * np.sin(self.angle), dy * np.cos(self.angle) - dx * np.sin(self.angle)

    def world(self, u: float, v: float, z: float) -> np.ndarray:
        return np.array([self.center[0] + u * np.cos(self.angle) - v * np.sin(self.angle),
                         self.center[1] + u * np.sin(self.angle) + v * np.cos(self.angle), z])

    def heights(self, u: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Height of the empty box and its heap of blocks over the table, at points given in its own frame."""
        half_l, half_w, half_t = self.length / 2, self.width / 2, self.thickness / 2
        inside = (np.abs(u) < half_l - half_t) & (np.abs(v) < half_w - half_t)
        on_wall = (np.abs(u) <= half_l + half_t) & (np.abs(v) <= half_w + half_t) & ~inside
        h = np.where(on_wall, self.wall, 0.0)
        h = np.where(inside, self.floor + np.where(u < 0, self.heap, 0.0), h)
        if self.partition is not None:
            h = np.where(inside & (np.abs(u) <= half_t), self.partition, h)
        return h


def square(u: np.ndarray, v: np.ndarray, at: tuple[float, float], edge: float = BLOCK) -> np.ndarray:
    return (np.abs(u - at[0]) <= edge / 2) & (np.abs(v - at[1]) <= edge / 2)


class MadeUpCamera:
    """When a camera took its frames, as far as the detector asks."""

    def __init__(self, frames: np.ndarray):
        self.color_time = self.depth_time = frames

    def depth_index_at(self, t: float) -> tuple[int, float]:
        nearest = int(np.abs(self.depth_time - t).argmin())
        return nearest, float(self.depth_time[nearest] - t)


class Table:
    """What the cameras' depth would map of a table with a box on it, as ``TableScene`` would hand it out.

    ``landed`` and ``taken`` list blocks as ``(time, u, v)``: one more in the target
    compartment from that time on, one less on the heap. ``paths`` are hands: each
    maps a time to the hand's place in the box's frame ``(u, v, z)``, or None while
    it is out of view. A hand over the box shows in the maps as an arm above it.
    ``pose`` gives the box at each time, for a box that is pushed. ``hidden`` marks
    cells no camera sees; ``through_eyes`` names cameras that see the table in
    their own way, each by a function ``(t, u, v, heights) -> heights``.
    ``no_frames`` are spans of time from which the recording holds no frames, of any
    camera or, as ``{camera: spans}``, of the cameras named.
    """

    def __init__(self, duration: float, box: MadeUpBox = MadeUpBox(), landed=(), taken=(), paths=(), cameras=("front", "side"),
                 pose=None, hidden=None, through_eyes=None, no_frames=()):
        self.duration, self.landed, self.taken, self.paths = duration, list(landed), list(taken), list(paths)
        self.pose = pose or (lambda t: box)
        self.hidden = hidden  # (u, v) -> mask of cells no camera sees
        self.through_eyes = through_eyes or {}
        self.serials = list(cameras)
        frames = np.arange(0.0, duration, 1.0 / RATE)
        lost = no_frames if isinstance(no_frames, dict) else {s: no_frames for s in cameras}
        self.cameras = {s: MadeUpCamera(frames[~np.any([(frames > a) & (frames < b) for a, b in lost.get(s, ())] or [np.zeros(len(frames), bool)], axis=0)])
                        for s in cameras}
        self.rig = SimpleNamespace(time_offset_s={})
        self._latest = None  # the surface last asked for: the cameras' maps of an instant are mostly made from one
        self._grids: dict = {}  # per box and map: its cells in the box's frame, and what the blocks add over time

    def working_region(self, hand_xy=None, margin_m=0.25) -> Region:
        return TABLE

    # Which depth frame of a camera is used for an instant, as in a recording's scene.
    depth_index_near = TableScene.depth_index_near

    def height_map(self, t: float, region: Region, cell_m: float = CELL, serials=None, max_height_m: float = 0.5) -> np.ndarray:
        """The highest surface any of the named cameras sees in each cell, as ``TableScene.height_map`` gives it: each in its frame nearest in time."""
        seen = []
        for serial in serials or self.serials:
            frames = self.cameras[serial].depth_time
            taken = float(frames[np.abs(frames - t).argmin()])
            if self._latest is None or self._latest[0] != (taken, region, cell_m):
                self._latest = ((taken, region, cell_m), self.surface(taken, region, cell_m))
            u, v, h = self._latest[1]
            eye = self.through_eyes.get(serial)
            seen.append(h if eye is None else eye(taken, u, v, h))
        return np.fmax.reduce(seen).astype(np.float32)

    def surface(self, t: float, region: Region, cell_m: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Box-frame coordinates of the cells of a map, and the height of what stands in each at time ``t``."""
        box = self.pose(t)
        if (box, region, cell_m) not in self._grids:
            u, v = box.frame(*np.meshgrid(*region.grid(cell_m)))
            # What the blocks that have come or gone add up to, after each of them in turn.
            moved = sorted([(when, BLOCK, bu, bv) for when, bu, bv in self.landed] + [(when, -BLOCK, bu, bv) for when, bu, bv in self.taken])
            added = np.cumsum([np.zeros(u.shape)] + [np.where(square(u, v, (bu, bv)), step, 0.0) for _, step, bu, bv in moved], axis=0)
            self._grids[box, region, cell_m] = (u, v, box.heights(u, v), np.array([when for when, _, _, _ in moved]), added)
        u, v, empty, whens, added = self._grids[box, region, cell_m]
        h = empty + added[np.searchsorted(whens, t, side="right")]
        for path in self.paths:
            at = path(t)
            if at is not None and abs(at[0]) <= box.length / 2 and abs(at[1]) <= box.width / 2:
                # The forearm above the opening, whatever the fingers do below.
                h = np.where(np.hypot(u - at[0], v - at[1]) <= 0.035, np.maximum(h, box.wall + 0.08), h)
        if self.hidden is not None:
            h = np.where(self.hidden(u, v), np.nan, h)
        return u, v, h


def through(*waypoints: tuple[float, tuple[float, float, float]]):
    """A hand's path: straight from each ``(time, (u, v, z))`` to the next; out of view before the first and after the last."""
    times = np.array([w[0] for w in waypoints])
    places = np.array([w[1] for w in waypoints], dtype=float)

    def path(t: float):
        if t < times[0] or t > times[-1]:
            return None
        return tuple(np.interp(t, times, places[:, k]) for k in range(3))

    return path


REST = (0.02, 0.24, 0.03)  # on the table behind the far wall, level with the partition


def carries(crossings: list[float], duration: float, rest=REST, afterward=None, shifts_at: float | None = None, sets_off_at: float | None = None):
    """A hand that carries one block over the partition at each of the given times.

    Returns its path, the blocks as they land and the blocks as they leave the heap.
    The palm passes the partition plane exactly at each crossing time. The hand sets
    off from ``rest`` a second before the first crossing, or at ``sets_off_at``, and
    ends at ``afterward``, by default back at rest. With ``shifts_at`` it moves 5 cm
    at that time, as a hand getting ready does, and lies still again until it sets off.
    """
    waypoints, landed, taken = [(0.0, rest)], [], []
    if shifts_at is not None:
        waypoints.append((shifts_at, rest))
        rest = (rest[0], rest[1] + 0.04, rest[2] + 0.03)
        waypoints.append((shifts_at + 0.3, rest))
    waypoints.append((crossings[0] - 1.0 if sets_off_at is None else sets_off_at, rest))
    for n, c in enumerate(crossings):
        pick = (-0.10 - 0.03 * (n % 3), -0.08 + 0.04 * (n % 5))
        drop = (0.10 + 0.03 * (n % 3), -0.08 + 0.04 * (n % 5))
        waypoints += [(c - 0.45, (*pick, 0.05)), (c - 0.15, (-0.06, 0.0, 0.26)), (c + 0.15, (0.06, 0.0, 0.26)),
                      (c + 0.45, (*drop, 0.06)), (c + 0.75, (0.0, 0.0, 0.26))]
        taken.append((c - 0.40, *pick))
        landed.append((c + 0.50, *drop))
    waypoints += [(crossings[-1] + 1.2, afterward or rest), (duration, afterward or rest)]
    return through(*waypoints), landed, taken


def tracked(table: Table, hands: dict, lost: tuple[tuple[float, float], ...] = (), jump: tuple[float, int, float] | None = None,
            off_until: tuple[float, tuple[float, float, float]] | None = None) -> Skeleton3D:
    """The hand tracker's account of hands on a made-up table: ``{side: path}``.

    The knuckles sit at the hand's place, the wrist 8 cm behind them on the side the
    arm comes from, and the fingertips hang 2 cm below the knuckles, spread along
    the partition. ``lost`` are spans in which no hand is reported;
    ``jump`` moves one fingertip ``(at time, fingertip, by meters along u)`` for one
    sample; ``off_until`` reports every hand displaced ``(until a time, by (du, dv, dz))``,
    as a tracker does that places a hand a little differently from one camera than from two.
    """
    time = np.arange(0.0, table.duration, 1.0 / RATE)
    out = []
    for side, path in hands.items():
        xyz = np.full((len(time), 21, 3), np.nan)
        for k, t in enumerate(time):
            at = path(float(t))
            if at is None or any(a <= t <= b for a, b in lost):
                continue
            if off_until is not None and t < off_until[0]:
                at = tuple(np.add(at, off_until[1]))
            box = table.pose(float(t))
            xyz[k] = box.world(*at)
            xyz[k, WRIST] = box.world(at[0], at[1] + PALM_LENGTH, at[2])
            for n, tip in enumerate(FINGERTIPS):
                along = jump[2] if jump is not None and n == jump[1] and abs(t - jump[0]) < 0.5 / RATE else 0.0
                xyz[k, tip] = box.world(at[0] + along, at[1] + 0.015 * (n - 2), at[2] - 0.02)
        seen = np.isfinite(xyz).all(axis=2)
        out.append(Hand3D(side, {}, xyz, np.where(seen, 5.0, np.nan), np.where(seen, TWO_VIEWS, MISSING).astype(np.uint8), np.zeros(seen.shape, bool)))
    return Skeleton3D(time=time, hands=out, cameras_used=table.serials)


_located: dict = {}


def read(table: Table, skeleton: Skeleton3D, review: dict | None = None, locate_afresh: bool = False, rules: dict | None = None):
    """Locate the box and read the test. Tables that differ only in what happens on them share the located box."""
    kind = (table.pose(0.0), table.hidden is None, len(table.serials), tuple(table.through_eyes))
    if locate_afresh or kind not in _located:
        _located[kind] = bbt.locate(table, skeleton)
        assert _located[kind] is not None
    return bbt.analyze(table, skeleton, dict(_located[kind]), review or {}, rules)


def a_test(crossings: list[float], duration: float, **table_options):
    path, landed, taken = carries(crossings, duration)
    table = Table(duration, landed=landed, taken=taken, paths=[path], **table_options)
    return table, tracked(table, {"right": path})


# ---------------------------------------------------------------------------
# Finding the box
# ---------------------------------------------------------------------------


def still_map(box: MadeUpBox) -> np.ndarray:
    return box.heights(*box.frame(*np.meshgrid(*TABLE.grid(CELL)))).astype(np.float32)


@pytest.mark.parametrize("angle_deg, center", [(35.0, (0.50, 0.05)), (0.0, (0.45, 0.0)), (90.0, (0.55, 0.10)), (-58.0, (0.48, -0.02))])
def test_the_box_is_measured_wherever_and_however_it_stands(angle_deg, center):
    box = MadeUpBox(center=center, angle=np.radians(angle_deg))
    found, score = bbt.find_box(still_map(box), TABLE, CELL)
    assert np.hypot(found.center[0] - center[0], found.center[1] - center[1]) < CELL
    assert abs(found.length - box.length) < 2 * CELL and abs(found.width - box.width) < 2 * CELL
    assert abs(found.wall_m - box.wall) < 0.002 and abs(found.floor_m - box.floor) < 0.002 and abs(found.partition_top_m - box.partition) < 0.002
    # The partition, wherever the box was described from: on its true line.
    on_partition = np.array([box.world(0.0, v, 0.0)[:2] for v in (-0.1, 0.0, 0.1)])
    assert np.abs(found.across(on_partition)).max() < CELL
    assert score > 0.9


@pytest.mark.parametrize("make", [dict(length=0.40, width=0.20, wall=0.06, partition=0.12, thickness=0.008, floor=0.006),
                                  dict(length=0.60, width=0.30, wall=0.10, partition=0.16, thickness=0.018, floor=0.015),
                                  dict(length=0.537, width=0.254, wall=0.085, partition=0.152, thickness=0.010)])
def test_a_box_of_another_make_is_measured_as_it_is(make):
    box = MadeUpBox(**make)
    found, score = bbt.find_box(still_map(box), TABLE, CELL)
    assert abs(found.length - box.length) < 2 * CELL and abs(found.width - box.width) < 2 * CELL and score > 0.9
    assert abs(found.wall_m - box.wall) < 0.002 and abs(found.floor_m - box.floor) < 0.002 and abs(found.partition_top_m - box.partition) < 0.002


def test_a_box_without_a_partition_is_not_this_test():
    assert bbt.find_box(still_map(MadeUpBox(partition=None)), TABLE, CELL) is None


def test_a_solid_block_with_a_ridge_is_not_a_box():
    solid = MadeUpBox(floor=0.085, heap=0.0)  # level with its own rim
    assert bbt.find_box(still_map(solid), TABLE, CELL) is None


def test_a_box_is_still_a_box_when_blocks_hide_the_floor_of_the_only_compartment_in_view():
    box = MadeUpBox()
    still = still_map(box)
    u, v = box.frame(*np.meshgrid(*TABLE.grid(CELL)))
    still[(u > 0.01) & (np.abs(u) < 0.25) & (np.abs(v) < 0.12)] = np.nan  # nothing is seen of the empty compartment
    found, _ = bbt.find_box(still, TABLE, CELL)
    # The floor is not taken to be the top of the heap.
    assert found.floor_m == pytest.approx(bbt.MAX_FLOOR_M)
    full = bbt._cells_over(found, TABLE, still.shape, int(np.sign(found.across(box.world(-0.13, 0.0, 0.0)))), CELL)
    assert bbt.heap_depth(still, full, found.floor_m) > bbt.MIN_HEAP_M


def test_an_empty_table_and_a_low_board_hold_no_box():
    xs, ys = TABLE.grid(CELL)
    empty = np.zeros((len(ys), len(xs)), np.float32)
    assert bbt.find_box(empty, TABLE, CELL) is None
    board = empty.copy()
    board[80:130, 90:140] = 0.03  # a pegboard: a low slab ...
    board[90:120:10, 100:130:10] = 0.05  # ... with pegs standing on it
    assert bbt.find_box(board, TABLE, CELL) is None


def test_what_stays_put_leaves_out_a_passing_arm_and_cells_seen_only_beneath_it():
    maps = np.zeros((10, 4, 4), np.float32)
    maps[:, 0, 0] = 0.05  # something fixed
    maps[3:6, 1, 1] = 0.30  # an arm passing over a cell in plain view
    maps[:, 2, 2] = np.nan  # a cell no camera sees ...
    maps[3:6, 2, 2] = 0.30  # ... except while the arm is over it
    still = bbt.still_heights(maps)
    assert still[0, 0] == pytest.approx(0.05) and still[1, 1] == pytest.approx(0.0)
    assert np.isnan(still[2, 2])


def test_a_box_frame_runs_from_the_source_to_the_target_and_back():
    box = bbt.Box(center=(0.5, 0.1), angle=0.6, length=0.5, width=0.26, wall_m=0.085, floor_m=0.012, partition_u=0.01,
                  partition_slope=0.02, partition_span=(-0.12, 0.12), partition_top_m=0.19)
    points = np.array([[0.31, 0.02], [0.62, 0.21], [0.5, 0.1]])
    u, v = box.frame(points)
    assert np.allclose(box.world(u, v), points)
    target, source = box.world(0.15, 0.0), box.world(-0.15, 0.0)
    assert box.across(target) == pytest.approx(0.14, abs=1e-3) and box.across(source) < 0
    assert box.over(target, bbt.TARGET, 0.02) and not box.over(target, bbt.SOURCE, 0.0)
    behind_the_wall = box.world(0.15, 0.20)
    assert not box.over(behind_the_wall, bbt.TARGET, 0.0)
    # Described from the other end, the same places lie on the other side.
    assert box.turned().across(target) == pytest.approx(-box.across(target)) and box.turned().over(target, bbt.SOURCE, 0.02)
    assert bbt.Box.from_dict(box.to_dict()) == box


def test_the_fuller_compartment_is_the_source():
    assert bbt.source_side({bbt.SOURCE: 0.040, bbt.TARGET: 0.005}) == bbt.SOURCE
    assert bbt.source_side({bbt.SOURCE: 0.004, bbt.TARGET: 0.030}) == bbt.TARGET
    # Only one compartment in view: it is the source if it holds blocks, else the other one must be.
    assert bbt.source_side({bbt.SOURCE: None, bbt.TARGET: 0.030}) == bbt.TARGET
    assert bbt.source_side({bbt.SOURCE: None, bbt.TARGET: 0.004}) == bbt.SOURCE
    assert bbt.source_side({bbt.SOURCE: None, bbt.TARGET: None}) is None


def test_locate_describes_the_box_from_the_end_that_holds_the_blocks():
    box = MadeUpBox()
    table = Table(10.0, box)
    apparatus = bbt.locate(table, Skeleton3D(time=np.arange(0.0, 10.0, 1.0 / RATE)))
    assert apparatus["score"] > 0.9 and apparatus["source_known"]
    assert apparatus["blocks_at_start_m"]["source"] == pytest.approx(box.heap, abs=0.003) and apparatus["blocks_at_start_m"]["target"] < 0.003
    found = bbt.Box.from_dict(apparatus)
    assert found.across(box.world(-0.15, 0.0, 0.0)) < 0 < found.across(box.world(0.15, 0.0, 0.0))
    source, target = np.array(apparatus["display"]["sites"])
    assert np.allclose(source, box.world(-0.13, 0.0, box.floor), atol=0.006) and np.allclose(target, box.world(0.13, 0.0, box.floor), atol=0.006)
    assert len(apparatus["display"]["outline"]) == 5 and len(apparatus["display"]["partition"]) == 4
    # The same box with the blocks at the other end is described the other way around.
    turned = bbt.Box.from_dict(bbt.locate(Table(10.0, replace(box, angle=box.angle + np.pi)), Skeleton3D(time=np.arange(0.0, 10.0, 1.0 / RATE))))
    assert turned.across(box.world(-0.15, 0.0, 0.0)) > 0


def test_locate_finds_nothing_on_a_table_without_the_box():
    table = Table(10.0, MadeUpBox(partition=None))
    assert bbt.locate(table, Skeleton3D(time=np.arange(0.0, 10.0, 1.0 / RATE))) is None


# ---------------------------------------------------------------------------
# The blocks
# ---------------------------------------------------------------------------


ARM = 0.004  # area an arm covers above the opening while it reaches in (m2)


def looks(states: str, heights: dict[int, np.ndarray] | None = None, step: float = 0.1, reach_m2: float = ARM):
    """A series of looks at a compartment: one letter per look (f free, r reached into, u cannot tell).

    ``heights`` maps the index of a look to the compartment's content from that look
    on; ``reach_m2`` is how much stands above the opening at the looks marked r.
    Returns what ``read_changes`` takes: times, states, heights and that area.
    """
    names = {"f": bbt.FREE, "r": bbt.REACHED_INTO, "u": bbt.UNKNOWN}
    content = np.zeros((len(states), 12, 12), np.float32)
    for k, layer in sorted((heights or {}).items()):
        content[k:] = layer
    return np.arange(len(states)) * step, np.array([names[s] for s in states]), content, np.array([reach_m2 if s == "r" else 0.0 for s in states])


def with_block(row: int, col: int, base: np.ndarray | None = None) -> np.ndarray:
    layer = np.zeros((12, 12), np.float32) if base is None else base.copy()
    layer[row:row + 6, col:col + 6] += BLOCK
    return layer


def test_a_block_that_arrives_while_a_hand_is_in_the_compartment_is_read_afterward():
    (change,) = bbt.read_changes(*looks("ffffrrrrffff", {6: with_block(2, 3)}), CELL, corner_xy=(1.0, 2.0))
    assert change.arrived and not change.taken and change.by_an_arm
    assert (change.start, change.end, change.reached_at) == pytest.approx((0.3, 0.8, 0.4))
    assert change.rose_m2 == pytest.approx(36 * CELL**2) and change.reach_m2 == pytest.approx(ARM)
    assert change.rose_at == pytest.approx((1.0 + 5.5 * CELL, 2.0 + 4.5 * CELL, BLOCK), abs=1e-4)


def test_a_visit_that_leaves_nothing_behind_is_reported_as_such():
    (change,) = bbt.read_changes(*looks("ffffrrrrffff"), CELL)
    assert not change.arrived and not change.taken and change.by_an_arm


def test_a_block_taken_from_the_heap_shows_as_a_patch_that_fell():
    (change,) = bbt.read_changes(*looks("ffffrrrrffff", {0: with_block(0, 0), 6: np.zeros((12, 12), np.float32)}), CELL)
    assert change.taken and not change.arrived


def test_blocks_only_pushed_about_were_not_taken():
    # One block lies elsewhere after the visit: a patch fell and one as large rose.
    (change,) = bbt.read_changes(*looks("ffffrrrrffff", {0: with_block(0, 0), 6: with_block(6, 6)}), CELL)
    assert change.fell_m2 == pytest.approx(change.rose_m2) and not change.taken


def test_a_block_that_arrives_with_nothing_reaching_in_is_found_and_timed():
    (change,) = bbt.read_changes(*looks("f" * 30, {17: with_block(4, 4)}), CELL)
    assert change.arrived and not change.by_an_arm and change.reached_at is None
    assert change.start < 1.7 <= change.end and change.end - change.start <= bbt.SETTLED_LOOKS * 0.1


def test_blocks_that_come_flying_one_after_another_are_each_found():
    first, both = with_block(0, 0), with_block(6, 6, with_block(0, 0))
    one, two = bbt.read_changes(*looks("f" * 50, {14: first, 33: both}), CELL)
    assert one.arrived and two.arrived and one.end < two.start
    assert one.start < 1.4 <= one.end and two.start < 3.3 <= two.end
    assert one.rose_at[:2] == pytest.approx((2.5 * CELL, 2.5 * CELL), abs=1e-4) and two.rose_at[:2] == pytest.approx((8.5 * CELL, 8.5 * CELL), abs=1e-4)


def test_a_heap_that_gives_way_by_itself_adds_no_block():
    # With nothing reaching in, a block that slides from one place to another is not one that arrived.
    (change,) = bbt.read_changes(*looks("f" * 30, {0: with_block(0, 0), 17: with_block(6, 6)}), CELL)
    assert change.rose_m2 >= bbt.MIN_PATCH_M2 and not change.arrived and not change.taken


def test_a_block_seen_in_flight_is_not_an_arm_reaching_in():
    (change,) = bbt.read_changes(*looks("fffffrfffff", {5: with_block(2, 3)}, reach_m2=BLOCK * BLOCK), CELL)
    assert change.arrived and change.reached_at == pytest.approx(0.5) and not change.by_an_arm


def test_a_block_still_rolling_when_the_hand_leaves_is_read_once_it_lies_still():
    rolling, at_rest = with_block(1, 1), with_block(5, 5)
    (change,) = bbt.read_changes(*looks("ffffrrrr" + "f" * 14, {6: rolling, 10: at_rest}), CELL)
    assert change.arrived and change.by_an_arm
    assert change.rose_at[:2] == pytest.approx((7.5 * CELL, 7.5 * CELL), abs=1e-4)  # where it came to rest, not where it first showed


def test_a_blocked_view_does_not_pass_for_an_arm_having_reached_in():
    (change,) = bbt.read_changes(*looks("ffffuuuuffff", {6: with_block(2, 3)}), CELL)
    assert change.arrived and not change.by_an_arm and change.reached_at is None


def test_what_happened_out_of_sight_is_not_known():
    # The compartment is out of view for four looks and holds a block more afterward: nobody can say whether an arm reached in.
    (change,) = bbt.read_changes(*looks("ffffuuuuffff", {6: with_block(2, 3)}), CELL)
    assert not change.seen_throughout and change.by_an_arm is None and change.arrived
    # In plain view all the while, it is known that none did.
    (change,) = bbt.read_changes(*looks("f" * 30, {17: with_block(4, 4)}), CELL)
    assert change.seen_throughout and change.by_an_arm is False
    # Out of sight, blocks that only changed places are no arrival, as when nothing reached in; nor is a block gone one that was taken.
    (change,) = bbt.read_changes(*looks("ffffuuuuffff", {0: with_block(0, 0), 6: with_block(6, 6)}), CELL)
    assert not change.arrived and not change.taken
    (change,) = bbt.read_changes(*looks("ffffuuuuffff", {0: with_block(0, 0), 6: np.zeros((12, 12), np.float32)}), CELL)
    assert not change.taken
    # An arm seen at any look in between settles it, whatever else was out of sight.
    (change,) = bbt.read_changes(*looks("ffffuurrffff", {6: with_block(2, 3)}), CELL)
    assert change.by_an_arm is True and not change.seen_throughout


def test_a_glimpse_between_two_visits_is_too_short_to_read():
    (change,) = bbt.read_changes(*looks("ffffrrffrrffff", {5: with_block(2, 3)}), CELL)
    assert (change.start, change.end) == pytest.approx((0.3, 1.0)) and change.arrived


def test_depth_flicker_along_edges_is_not_a_block():
    flicker = np.zeros((12, 12), bool)
    flicker[3, :] = True  # one row of cells
    flicker[:, 8] = True
    assert bbt.largest_patch(flicker, CELL) == (0.0, None)
    area, middle = bbt.largest_patch(with_block(2, 3) > 0, CELL)
    assert area == pytest.approx(36 * CELL**2) and middle == (4.5, 5.5)


def test_states_are_reported_as_runs():
    times, states, _, _ = looks("ffrru")
    assert bbt.run_lengths(times, states, 0.1) == [[0.0, 0.2, bbt.FREE], [0.2, 0.4, bbt.REACHED_INTO], [0.4, 0.5, bbt.UNKNOWN]]


# ---------------------------------------------------------------------------
# The walls: is the box still where it was
# ---------------------------------------------------------------------------


def walls_seen(placed: MadeUpBox, expected: MadeUpBox) -> np.ndarray:
    found, _ = bbt.find_box(still_map(expected), TABLE, CELL)
    plan = bbt.layout(found, CELL)
    height = placed.heights(*placed.frame(*np.meshgrid(*plan.region.grid(CELL)))).astype(np.float32)
    return bbt.wall_offsets(height, plan, found.wall_m, CELL)


def test_walls_are_found_where_the_box_stands():
    assert np.abs(walls_seen(MadeUpBox(), MadeUpBox())).max() <= CELL


def test_a_pushed_box_shows_in_its_walls():
    box = MadeUpBox(angle=0.0, center=(0.5, 0.0))
    along = walls_seen(replace(box, center=(0.512, 0.0)), box)  # 12 mm along its length: the end walls move
    assert np.sort(np.abs(along))[-4:] == pytest.approx(0.012, abs=CELL) and np.sort(np.abs(along))[:4].max() <= CELL
    turned = walls_seen(replace(box, angle=np.radians(4.0)), box)  # turned about its middle: the long walls swing out
    assert np.nanmax(np.abs(turned)) > bbt.MOVE_TOLERANCE_M


def test_a_box_that_is_gone_is_told_from_one_that_is_hidden():
    box = MadeUpBox()
    assert np.isinf(walls_seen(replace(box, center=(0.80, 0.30)), box)).all()
    found, _ = bbt.find_box(still_map(box), TABLE, CELL)
    plan = bbt.layout(found, CELL)
    unseen = np.full((len(plan.region.grid(CELL)[1]), len(plan.region.grid(CELL)[0])), np.nan, np.float32)
    assert np.isnan(bbt.wall_offsets(unseen, plan, found.wall_m, CELL)).all()


def test_a_wall_whose_line_runs_between_two_rows_of_cells_is_read_like_any_other():
    # A box standing square to the map has its walls there: no cell lies on the line, three lie just beyond 2 mm on either side of it.
    wall = bbt.HalfWall(cells=np.arange(6), across=np.array([-0.002000001, 0.002000001] * 3), step=np.repeat(np.arange(3), 2), steps=3)
    plan = bbt.Layout(TABLE, {}, {}, [wall])
    hidden, gone = np.full((2, 3), np.nan, np.float32), np.zeros((2, 3), np.float32)
    assert np.isnan(bbt.wall_offsets(hidden, plan, 0.085, CELL)).all() and np.isinf(bbt.wall_offsets(gone, plan, 0.085, CELL)).all()


# ---------------------------------------------------------------------------
# The hand
# ---------------------------------------------------------------------------


def sides(across_rows, over="by side"):
    across = np.array(across_rows, dtype=float)
    over_source = (across < 0) if over == "by side" else np.zeros(across.shape, bool)
    over_target = (across > 0) if over == "by side" else np.zeros(across.shape, bool)
    return bbt.fingertip_side(across, over_source, over_target)


def test_two_fingertips_past_the_partition_put_the_hand_over_a_compartment():
    side, lead = sides([[-0.10, -0.09, -0.08, -0.07, -0.06],   # all on the source side
                        [0.05, -0.09, -0.08, -0.07, -0.06],    # one keypoint has jumped across: still there
                        [0.05, 0.04, -0.03, -0.03, -0.04],     # two well across, the others trailing
                        [0.05, 0.01, -0.01, -0.03, -0.04],     # only one beyond the margin: over neither
                        [np.nan, np.nan, 0.06, np.nan, np.nan],  # the only fingertip tracked
                        [np.nan] * 5])
    assert side.tolist() == [bbt.SOURCE, bbt.SOURCE, bbt.TARGET, 0, bbt.TARGET, 0]
    assert lead[:5] == pytest.approx([-0.07, -0.06, 0.04, 0.01, 0.06]) and np.isnan(lead[5])


def test_fingertips_beside_the_box_are_over_no_compartment():
    side, _ = sides([[0.06, 0.06, 0.05, 0.05, 0.04], [-0.06, -0.06, -0.05, -0.05, -0.04]], over="nowhere")
    assert side.tolist() == [0, 0]


def path_of(*legs, down_beyond: float = 0.10):
    """Per-sample distance past the partition from ``(value from, value to, samples)`` legs; None for untracked samples.

    Returns what ``excursions`` takes: times, sides, distances, and whether the fingertips are down at the blocks,
    which this hand is wherever it is ``down_beyond`` or more on the source side.
    """
    lead = np.concatenate([np.full(n, np.nan) if a is None else np.linspace(a, b, n) for a, b, n in legs])
    side = np.where(lead >= bbt.SIDE_MARGIN_M, bbt.TARGET, np.where(lead <= -bbt.SIDE_MARGIN_M, bbt.SOURCE, 0))
    with np.errstate(invalid="ignore"):
        return np.arange(len(lead)) / RATE, side, lead, lead <= -down_beyond


def test_one_trip_over_and_back():
    time, side, lead, down = path_of((-0.15, -0.15, 30), (-0.15, 0.15, 31), (0.15, 0.15, 30), (0.15, -0.15, 31), (-0.15, -0.15, 30))
    (trip,) = bbt.excursions(time, side, lead, down)
    assert trip.crossed == pytest.approx(45 / RATE, abs=0.5 / RATE) and trip.crossing_seen
    assert trip.left_source < trip.crossed < trip.over_target and trip.over_target - trip.left_source < 0.1
    # Back when the fingertips are down at the blocks again, 10 cm on the source side for this hand.
    assert trip.since == 0.0 and trip.reach_m == pytest.approx(0.15) and trip.back == pytest.approx(time[116], abs=2 / RATE)


def test_hovering_and_dipping_twice_is_one_trip():
    trips = bbt.excursions(*path_of((-0.15, 0.06, 30), (0.06, -0.01, 10), (-0.01, 0.08, 10), (0.08, 0.0, 10), (0.0, 0.10, 10), (0.10, -0.15, 30)))
    assert len(trips) == 1 and trips[0].reach_m == pytest.approx(0.10)


def test_trembling_to_and_fro_across_the_partition_with_a_block_is_one_trip():
    # Up from the blocks, then four times 6 cm to either side of the partition without going down, then on to put the block
    # down and back to the blocks.
    legs = [(-0.15, 0.06, 30)] + [(0.06, -0.06, 8), (-0.06, 0.06, 8)] * 4 + [(0.06, 0.15, 10), (0.15, -0.15, 30)]
    time, side, lead, down = path_of(*legs)
    (trip,) = bbt.excursions(time, side, lead, down)
    assert trip.crossed == pytest.approx(time[21], abs=1.5 / RATE) and trip.reach_m == pytest.approx(0.15)
    assert trip.back == time[np.flatnonzero(down & (time > 1.0))[0]]  # not before it is down at the blocks again
    # A hand that goes down to the blocks each time made a trip each time.
    assert len(bbt.excursions(*path_of(*legs, down_beyond=0.05))) == 5


def test_each_return_to_the_source_arms_the_next_trip():
    legs = [(-0.15, 0.15, 20), (0.15, -0.15, 20)] * 3
    assert len(bbt.excursions(*path_of(*legs))) == 3


def test_a_hand_first_seen_over_the_target_made_no_trip_in_this_recording():
    assert bbt.excursions(*path_of((0.15, 0.15, 20), (0.15, -0.15, 20), (-0.15, -0.15, 20))) == []


def test_a_crossing_made_while_the_hand_was_not_tracked_is_bracketed_not_timed():
    time, side, lead, down = path_of((-0.15, -0.10, 20), (None, None, 30), (0.12, 0.15, 20))
    (trip,) = bbt.excursions(time, side, lead, down)
    assert not trip.crossing_seen and trip.back is None
    assert trip.left_source == pytest.approx(time[19]) and trip.over_target == pytest.approx(time[50])
    assert trip.crossed == pytest.approx((time[19] + time[50]) / 2)


def test_a_hand_left_a_place_between_being_there_and_being_clear_of_it():
    time = np.arange(0.0, 3.0, 1.0 / RATE)
    away = np.interp(time, [0.0, 1.0, 1.5, 3.0], [0.0, 0.0, 0.20, 0.20])  # there until 1.0 s, then off at 40 cm/s
    earliest, latest = bbt.set_off(time, away, int(np.searchsorted(time, 1.4)))
    assert earliest == pytest.approx(1.025, abs=1 / RATE) and latest == pytest.approx(1.05, abs=1.5 / RATE)
    # A place it lay 5 mm beside: what counts is how much farther off it got.
    earliest, latest = bbt.set_off(time, away + 0.005, int(np.searchsorted(time, 1.4)))
    assert earliest == pytest.approx(1.025, abs=1 / RATE) and latest == pytest.approx(1.05, abs=1.5 / RATE)


def test_the_last_leaving_counts_and_a_gap_in_the_track_is_no_leaving():
    time = np.arange(0.0, 4.0, 1.0 / RATE)
    away = np.interp(time, [0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0], [0.0, 0.0, 0.2, 0.0, 0.0, 0.2, 0.2])  # off, back, and off again at 2.5 s
    earliest, latest = bbt.set_off(time, away, int(np.searchsorted(time, 3.0)))
    assert 2.5 < earliest < latest < 2.6
    away[int(2.2 * RATE):int(2.4 * RATE)] = np.nan
    assert bbt.set_off(time, away, int(np.searchsorted(time, 3.0))) == (earliest, latest)
    # Lost while it was there and found again clear of it: it left somewhere in between.
    away[int(2.4 * RATE):int(2.8 * RATE)] = np.nan
    earliest, latest = bbt.set_off(time, away, int(np.searchsorted(time, 3.0)))
    assert earliest == pytest.approx(2.2, abs=2 / RATE) and latest == pytest.approx(2.8, abs=2 / RATE)


def test_a_step_that_no_movement_led_up_to_is_taken_out_of_a_path():
    path = np.zeros((40, 2, 3))  # the palm and the fingertips, lying still
    path[:15] += (0.03, 0.02, -0.02)  # placed 4 cm off until a second camera sees the resting hand
    path[30:, :, 0] += np.linspace(0.02, 0.20, 10)[:, None]  # later the hand moves off
    joined = bbt.joined_up(path)
    assert np.allclose(joined[:15], 0.0) and np.allclose(joined[15:], path[15:])
    # A hand on the move keeps every step it made, and a gap in the track stays a gap.
    moving = np.linspace(0.0, 0.5, 40)[:, None, None] * np.array([1.0, 0.0, 0.0]) * np.ones((1, 2, 1))
    assert np.allclose(bbt.joined_up(moving), moving)
    path[20] = np.nan
    assert np.isnan(bbt.joined_up(path)[20]).all() and np.allclose(bbt.joined_up(path)[:15], 0.0)
    # A shift of the fingertips alone, as when a second camera first sees them, is taken out as well.
    path = np.zeros((40, 2, 3))
    path[:15, 1] += (0.0, 0.03, 0.0)
    assert np.allclose(bbt.joined_up(path), 0.0)


def test_pairs_are_one_to_one_and_the_longest_overlap_wins():
    trips = [(0.0, 1.0), (1.0, 2.0), (5.0, 6.0)]
    blocks = [(0.8, 1.9), (7.0, 8.0)]
    assert bbt.pair_up(trips, blocks) == {1: 0}
    assert bbt.pair_up(trips, [(0.2, 0.9), (0.95, 1.6), (5.5, 9.0)]) == {0: 0, 1: 1, 2: 2}
    assert bbt.pair_up([], blocks) == {}


# ---------------------------------------------------------------------------
# Whole tests
# ---------------------------------------------------------------------------


def test_every_carry_is_found_timed_and_confirmed():
    crossings = [2.0, 4.0, 6.5, 8.5, 12.0]
    table, skeleton = a_test(crossings, 15.0)
    result = read(table, skeleton)
    assert [e.kind for e in result.events] == ["transfer"] * 5
    assert [e.time for e in result.events] == pytest.approx(crossings, abs=0.02)
    for event in result.events:
        # The span is the time the fingertips took from clearly one side to clearly the other: 0.1 s, to the nearest samples.
        assert event.earliest < event.time < event.latest and event.latest - event.earliest <= 0.1 + 2 / RATE
        assert event.confidence == CONFIRMED and event.hand == "right" and event.flags == [] and event.site == 1
        assert event.evidence["counted"] and event.evidence["block_arrived"] and event.evidence["block_taken"]
    landed = np.array([e.evidence["landed_at"] for e in result.events])
    box = MadeUpBox()
    assert np.allclose(landed[0], box.world(0.10, -0.08, box.floor + BLOCK), atol=0.006)
    assert result.working_hand == "right" and result.notes == []
    # Counts that nothing lowers carry no reason: what each counts is in its name.
    assert result.counts == {"transfers_in_recording": Value(5.0, "blocks"), "fingertips_did_not_cross": Value(0.0, "blocks"),
                             "single_channel": Value(0.0, "blocks")}
    # The states of both compartments cover the recording without a gap.
    for site in (0, 1):
        runs = result.site_states[site]
        assert runs[0][0] == 0.0 and runs[-1][1] == pytest.approx(15.0, abs=0.1)
        assert all(a[1] == b[0] for a, b in zip(runs[:-1], runs[1:]))
        assert {state for _, _, state in runs} == {bbt.FREE, bbt.REACHED_INTO}


def test_a_test_at_a_box_of_another_make_is_read_the_same():
    box = MadeUpBox(center=(0.48, 0.02), angle=np.radians(-20.0), length=0.46, width=0.24, wall=0.06, partition=0.13, thickness=0.008, floor=0.006, heap=0.03)
    crossings = [2.0, 4.0, 6.5]
    path, landed, taken = carries(crossings, 10.0)
    table = Table(10.0, box, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"left": path}), {"trial_start_s": 0.5}, rules={"bbt_seconds": 9.0})
    assert [e.time for e in result.events] == pytest.approx(crossings, abs=0.02) and all(e.confidence == CONFIRMED for e in result.events)
    assert result.outcome.value == 3 and result.outcome.status == MEASURED and result.working_hand == "left" and result.notes == []
    assert result.apparatus["wall_m"] == pytest.approx(0.06, abs=0.002) and result.apparatus["length"] == pytest.approx(0.46, abs=2 * CELL)


@pytest.fixture(scope="module")
def a_full_minute():
    """Twenty-four carries within a minute of the first reach at 2.0 s (the last at 60.5 s), and one more at 62.8 s."""
    return a_test([3.0 + 2.5 * n for n in range(24)] + [62.8], 65.0)


def test_the_sixty_seconds_run_from_the_first_reach(a_full_minute):
    result = read(*a_full_minute)
    trial = result.trial
    assert trial.start == pytest.approx(2.0, abs=0.06) and trial.start_span[0] <= 2.0 + 2 / RATE and trial.start_span[1] >= 2.0
    assert trial.end == pytest.approx(trial.start + 60.0) and trial.end_span == pytest.approx((trial.start_span[0] + 60.0, trial.start_span[1] + 60.0))
    assert (trial.start_source, trial.end_source, trial.status) == ("auto", "auto", "completed")
    assert result.outcome_label == "Blocks in 60 s" and result.outcome.unit == "blocks"
    # The carry after the minute is seen and not scored.
    assert len(result.events) == 25 and result.outcome.value == 24 and result.counts["transfers_in_recording"].value == 25
    # Estimated, and only because nobody recorded the word "Go".
    assert result.outcome.status == ESTIMATED and len(result.outcome.reasons) == 1 and "start signal" in result.outcome.reasons[0]


def test_a_hand_that_shifts_before_it_reaches_starts_the_test_with_the_reach():
    # The hand moves 5 cm at 2.2 s and waits half a second; it sets off for the blocks at 3.0 s. The clinic's test lasts six seconds.
    path, landed, taken = carries([4.0, 6.0, 8.6, 10.6], 13.0, shifts_at=2.2)
    table = Table(13.0, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}), rules={"bbt_seconds": 6.0})
    assert result.trial.start == pytest.approx(3.0, abs=0.08) and result.trial.end == pytest.approx(result.trial.start + 6.0)
    assert result.outcome_label == "Blocks in 6 s" and result.outcome.value == 3 and result.outcome.status == ESTIMATED
    # The earlier movement is reported, with its effect on the count: the carry at 8.6 s comes after 2.2 + 6 s.
    assert any("left its resting place 0.7 s before it reached out" in reason and "the count is 2" in reason for reason in result.outcome.reasons)
    # A hand that shifts and then lies still for a second or more reaches out from a rest like any other.
    path, landed, taken = carries([4.0, 6.0, 8.6, 10.6], 13.0, shifts_at=1.0)
    table = Table(13.0, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}), rules={"bbt_seconds": 6.0})
    assert result.trial.start == pytest.approx(3.0, abs=0.08) and len(result.outcome.reasons) == 1


def test_the_length_of_the_test_is_the_clinics_to_set(a_full_minute):
    result = read(*a_full_minute, rules={"bbt_seconds": 30.0})
    assert result.trial.end == pytest.approx(result.trial.start + 30.0) and result.trial.end_rule == "30 seconds after the start"
    assert result.outcome_label == "Blocks in 30 s" and result.outcome.value == 12 and len(result.events) == 25
    assert read(*a_full_minute, rules={}).outcome.value == 24


def test_with_the_start_given_by_the_clinician_a_clean_count_is_measured(a_full_minute):
    result = read(*a_full_minute, {"trial_start_s": 2.5})
    assert (result.trial.start, result.trial.end, result.trial.start_source) == (2.5, 62.5, "clinician")
    assert result.outcome.value == 24 and result.outcome.status == MEASURED and result.outcome.reasons == []


def test_a_recording_that_stops_early_gives_the_count_so_far_and_says_so():
    table, skeleton = a_test([2.0, 4.0, 6.0, 8.0], 10.0)
    result = read(table, skeleton)
    assert result.trial.status == "recording ended" and result.trial.end == pytest.approx(result.trial.start + 60.0)
    assert result.outcome.value == 4 and result.outcome.status == UNRELIABLE
    # What makes the count unreliable comes before the start taken from the first reach: the app shows only the first reason.
    assert result.outcome.reasons[0].startswith("The recording ends 51") and "9.0 s that were recorded" in result.outcome.reasons[0]
    assert "start signal" in result.outcome.reasons[1]


def test_the_clinician_sets_the_window_and_the_hand():
    table, skeleton = a_test([2.0, 4.0, 6.0, 8.0, 10.0], 12.0)
    result = read(table, skeleton, {"trial_start_s": 3.0, "trial_end_s": 9.0, "hand": "left"})
    assert (result.trial.start, result.trial.end, result.trial.start_source, result.trial.end_source) == (3.0, 9.0, "clinician", "clinician")
    assert result.trial.start_rule == result.trial.end_rule == "set by the clinician"
    assert result.trial.status == "completed" and result.outcome.value == 3
    # Blocks counted over six seconds are another score than blocks counted over the test's sixty, and are named so; a
    # window the clinician set is no reason to trust the count less.
    assert result.outcome_label == "Blocks in 6 s" and result.outcome.status == MEASURED and result.outcome.reasons == []
    # No hand was recognized as a left hand: the clinician is believed, and the count is not held to be less sure for it.
    assert result.working_hand == "left" and result.notes == []
    # The carries inside the window are the items of the score. The one before it and the one after it are listed, say
    # why they are not counted, and are among the carries in the whole recording; their remarks are about the carry only.
    assert [(e.evidence["counted"], e.evidence.get("why_not_counted"), e.flags) for e in result.events] == [
        (False, bbt.BEFORE_START, []), (True, None, []), (True, None, []), (True, None, []), (False, bbt.AFTER_END, [])]
    assert result.counts["transfers_in_recording"] == Value(5.0, "blocks")
    # An end before the start leaves nothing to count in, so there is no count.
    result = read(table, skeleton, {"trial_start_s": 6.0, "trial_end_s": 3.0})
    assert result.outcome.value is None and result.outcome.status == "unavailable" and "before its start" in result.outcome.reasons[0]
    assert result.trial.status == "not found" and result.trial.progress == ""
    assert result.counts["single_channel"] == Value.missing("blocks", result.outcome.reasons[0]) and result.outcome_label == "Blocks in 60 s"


def test_an_end_set_after_the_test_was_over_names_the_longer_count(a_full_minute):
    # The test ran from 2.5 s; the clinician's end at 64.0 s takes in the carry at 62.8 s as well.
    result = read(*a_full_minute, {"trial_start_s": 2.5, "trial_end_s": 64.0})
    assert (result.trial.end, result.trial.status, result.outcome.value) == (64.0, "completed", 25)
    assert result.outcome_label == "Blocks in 61.5 s" and result.outcome.status == MEASURED and result.outcome.reasons == []
    # An end after the recording stopped: named by the time set, and the time that was not recorded weighs on the count.
    result = read(*a_full_minute, {"trial_start_s": 2.5, "trial_end_s": 70.0})
    assert (result.outcome_label, result.trial.status, result.outcome.value, result.outcome.status) == ("Blocks in 67.5 s", "recording ended", 25, UNRELIABLE)
    assert any("recording ends 5.0 s before the timed part is over" in reason for reason in result.outcome.reasons)
    # An end set at the very end of the timeline, one frame after the last, lies within the recording.
    result = read(*a_full_minute, {"trial_start_s": 2.5, "trial_end_s": 65.0})
    assert (result.outcome_label, result.trial.status, result.outcome.value, result.outcome.status) == ("Blocks in 62.5 s", "completed", 25, MEASURED)
    # An end set 0.06 s after where the rule puts it, less than one look at the box later, changes neither the count nor its
    # name, although 60.06 s would round to 60.1 s.
    result = read(*a_full_minute, {"trial_start_s": 2.5, "trial_end_s": 62.56})
    assert (result.outcome_label, result.outcome.value, result.outcome.status) == ("Blocks in 60 s", 24, MEASURED)


def test_the_hand_the_clinician_names_is_the_one_that_made_the_carries():
    path, landed, taken = carries([2.0, 4.0, 6.0, 8.0], 13.0)
    helper, helped, helper_took = carries([10.5], 13.0, rest=(0.0, -0.24, 0.03))
    table = Table(13.0, landed=landed + helped, taken=taken + helper_took, paths=[path, helper])
    both = tracked(table, {"right": path, "left": helper})
    # Both hands carried: the one the clinician names did the test, however few its carries.
    result = read(table, both, {"hand": "left", "trial_start_s": 1.0})
    assert result.working_hand == "left" and result.working_hand_index == 1 and result.outcome.value == 1
    assert sum(e.evidence.get("why_not_counted") == bbt.OTHER_HAND for e in result.events) == 4
    # The score has already left those carries out by the rules of the test: a remark, not a note that lowers the trust in it.
    assert any("4 carries were made by another hand" in remark for remark in result.remarks)
    assert not any("another hand" in note for note in result.notes)
    # By default the test begins with the first reach of the named hand; what the other hand did before is not part of it.
    result = read(table, both, {"hand": "left"})
    assert result.trial.start == pytest.approx(9.5, abs=0.08) and result.outcome.value == 1 and result.notes == []
    # The other hand only lies on the rim and is the one taken for a left hand; the hand that carried is still the left hand.
    resting = through((0.0, (0.20, 0.10, 0.10)), (13.0, (0.21, 0.10, 0.10)))
    table = Table(13.0, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"left": resting, "right": path}), {"hand": "left"})
    assert result.working_hand == "left" and result.working_hand_index == 1 and result.outcome.value == 4
    assert all(e.flags == [] for e in result.events) and not any("left" in note for note in result.notes)


def test_the_hand_the_clinician_names_counts_only_where_it_carried_in_the_timed_part():
    # The clinician names the left hand. An examiner's hand, taken for a left one, carried five blocks to show how; the
    # child's, taken for a right one, then carried three. In the start and end the clinician set around the child's
    # carries, the left hand carried nothing: the hand that carried there did the test, under the side the clinician named.
    shown, shown_landed, shown_took = carries([2.0, 3.5, 5.0, 6.5, 8.0], 16.0)
    tried, tried_landed, tried_took = carries([11.0, 12.5, 14.0], 16.0, rest=(0.0, -0.24, 0.03))
    examiner = lambda t: shown(t) if t <= 9.3 else None  # noqa: E731
    child = lambda t: tried(t) if t >= 9.6 else None  # noqa: E731
    table = Table(16.0, landed=shown_landed + tried_landed, taken=shown_took + tried_took, paths=[examiner, child], cameras=("front",))
    skeleton = tracked(table, {"left": examiner, "right": child})
    result = read(table, skeleton, {"hand": "left", "trial_start_s": 10.0, "trial_end_s": 15.5})
    assert (result.working_hand_index, result.working_hand, result.outcome.value) == (1, "left", 3) and result.remarks == []


def test_a_block_tossed_over_is_reported_and_not_counted():
    # After two carries the hand goes back to the heap and stays there; at 7 s a block still lands on the other side.
    path, landed, taken = carries([2.0, 4.0], 12.0, afterward=(-0.12, 0.05, 0.05))
    table = Table(12.0, landed=landed + [(7.0, 0.16, 0.08)], taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}))
    assert len(result.events) == 3
    toss = result.events[-1]
    assert toss.evidence["why_not_counted"] == bbt.NO_CROSSING and toss.flags == []
    assert not toss.evidence["counted"] and toss.evidence["hand_crossed"] is False
    assert toss.earliest <= 7.0 <= toss.latest and toss.latest - toss.earliest < 0.5
    assert result.counts["fingertips_did_not_cross"].value == 1 and result.counts["transfers_in_recording"].value == 2
    assert result.outcome.value == 2 and any("By the rules of the test these are not counted" in remark for remark in result.remarks)
    assert result.notes == []


def test_blocks_that_arrive_while_the_hand_is_not_tracked_count_only_if_something_reached_in():
    path, landed, taken = carries([2.0, 4.0, 6.0, 8.0], 14.0)
    table = Table(14.0, landed=landed + [(11.0, 0.16, 0.08)], taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}, lost=((3.2, 7.0), (10.5, 11.5))))
    assert [e.time for e in result.events] == pytest.approx([2.0, 4.0, 6.0, 8.0, 11.0], abs=0.25)
    seen, unseen_a, unseen_b, seen_again, from_nowhere = result.events
    assert seen.confidence == seen_again.confidence == CONFIRMED and seen.flags == []
    for event in (unseen_a, unseen_b):
        assert event.flags == [bbt.NOT_SEEN_CROSSING] and event.confidence == SINGLE and event.evidence["counted"] and event.hand is None
        assert event.earliest <= event.time <= event.latest
    # The fifth block lay there after a second in which the hand was lost, and nothing was seen reaching in. A carry that
    # went unseen would be missing from the count, so this is a note.
    assert from_nowhere.flags == [bbt.NOT_SEEN_CROSSING] and from_nowhere.confidence == INFERRED and not from_nowhere.evidence["counted"]
    assert from_nowhere.evidence["why_not_counted"] == bbt.NOTHING_REACHED_IN
    assert all("why_not_counted" not in e.evidence for e in result.events[:4])
    assert any("listed, not counted" in note for note in result.notes)
    assert result.outcome.value == 4 and result.counts["single_channel"].value == 2
    assert any("2 of the 4 carries" in reason for reason in result.outcome.reasons)
    # This reason is about the fingertips, which the count uses. The quality panel reports how long the palm was tracked.
    assert ("The fingertips could not be located to within 30 mm for 5 s of the timed part; a carry made then is counted only if its block was "
            "seen to arrive.") in result.outcome.reasons


def test_without_any_hand_track_the_blocks_alone_are_counted_and_marked():
    path, landed, taken = carries([2.0, 4.0, 6.0], 10.0)
    table = Table(10.0, landed=landed, taken=taken, paths=[path])
    result = read(table, Skeleton3D(time=np.arange(0.0, 10.0, 1.0 / RATE)))
    assert len(result.events) == 3 and all(e.flags == [bbt.NOT_SEEN_CROSSING] and e.confidence == SINGLE for e in result.events)
    assert result.working_hand is None and result.outcome.value == 3 and result.outcome.status == UNRELIABLE
    # The start is the first thing seen reaching for the blocks, and the rule says so.
    assert 1.0 < result.trial.start < 2.0 and "an arm came to reach into" in result.trial.start_rule and "not tracked" in result.trial.start_rule
    assert any("No hand was tracked" in note for note in result.notes)


TARGET_OUT_OF_SIGHT = dict(hidden=lambda u, v: (u > 0.01) & (u < 0.25) & (np.abs(v) < 0.12))


def test_a_carry_of_which_the_blocks_show_nothing_is_single():
    path, landed, _ = carries([2.0, 4.0, 6.0], 10.0)
    table = Table(10.0, landed=landed, taken=[], paths=[path], **TARGET_OUT_OF_SIGHT)
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 0.5, "trial_end_s": 9.5})
    assert len(result.events) == 3
    assert all(e.confidence == SINGLE and e.evidence["block_arrived"] is None and e.evidence["block_taken"] is False for e in result.events)
    # The hand was seen crossing each time: counted, on the stated assumption that it carried a block.
    assert result.outcome.value == 3 and result.outcome.status == ESTIMATED and result.counts["single_channel"].value == 3
    assert any("For 3 of the 3 carries" in reason for reason in result.outcome.reasons)
    assert any("receiving the blocks could not be read" in note for note in result.notes)


def test_where_the_target_compartment_is_out_of_sight_a_block_gone_from_the_heap_confirms():
    path, landed, taken = carries([2.0, 4.0, 6.0], 10.0)
    table = Table(10.0, landed=landed, taken=taken, paths=[path], **TARGET_OUT_OF_SIGHT)
    result = read(table, tracked(table, {"right": path}))
    assert len(result.events) == 3
    assert all(e.confidence == CONFIRMED and e.evidence["block_arrived"] is None and e.evidence["block_taken"] for e in result.events)


def test_a_compartment_holding_the_blocks_that_is_out_of_sight_takes_nothing_from_the_reading():
    path, landed, taken = carries([2.0, 4.0, 6.0], 10.0)
    table = Table(10.0, landed=landed, taken=taken, paths=[path], hidden=lambda u, v: (u < -0.01) & (u > -0.25) & (np.abs(v) < 0.12))
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 0.5}, rules={"bbt_seconds": 9.0})
    assert len(result.events) == 3 and all(e.confidence == CONFIRMED and e.evidence["block_taken"] is None for e in result.events)
    assert result.outcome.status == MEASURED and result.notes == []
    # With the other compartment out of sight as well, the hand is the only evidence, and the result says so.
    table = Table(10.0, landed=landed, taken=taken, paths=[path], hidden=lambda u, v: (np.abs(u) > 0.01) & (np.abs(u) < 0.25) & (np.abs(v) < 0.12))
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 0.5}, rules={"bbt_seconds": 9.0})
    assert result.outcome.value == 3 and result.outcome.status == ESTIMATED and all(e.confidence == SINGLE for e in result.events)
    assert result.notes == ["Neither compartment could be read at any time, so no block was seen leaving or arriving."]
    assert any("For 3 of the 3 carries" in reason and "could not be read at the time" in reason for reason in result.outcome.reasons)


def test_a_block_gone_from_the_heap_does_not_outweigh_a_target_compartment_that_stayed_as_it_was():
    # The second block bounces out of the box: carried over, so it counts, but nothing shows where it should lie.
    path, landed, taken = carries([2.0, 4.0, 6.0], 10.0)
    table = Table(10.0, landed=[landed[0], landed[2]], taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 0.5, "trial_end_s": 9.5})
    first, bounced, third = result.events
    assert first.confidence == third.confidence == CONFIRMED
    assert bounced.confidence == SINGLE and bounced.evidence["counted"] and bounced.evidence["block_arrived"] is False and bounced.evidence["block_taken"]
    assert result.outcome.value == 3 and result.outcome.status == ESTIMATED and result.counts["single_channel"].value == 1
    assert result.counts["transfers_in_recording"] == Value(3.0, "blocks", ESTIMATED, ["1 of the 3 carries was shown by the hand or by the blocks alone, not by both."])
    assert any("For 1 of the 3 carries" in reason and "no block was seen to arrive" in reason for reason in result.outcome.reasons)


def test_each_compartment_is_read_by_the_camera_that_sees_into_it():
    def side_camera(t, u, v, h):
        """Sees nothing of the target compartment but a strip over the partition, and that unsteadily."""
        strip = (u > 0.02) & (u < 0.08) & (np.abs(v) < 0.11)
        seen = np.where((u > 0.0) & ~strip, np.nan, h)
        wavering = strip & (np.abs(v) < 0.02) & (int(t / 0.4) % 2 == 1)
        return np.where(wavering, seen + 0.02, seen)

    table, skeleton = a_test([2.0, 4.0, 6.0], 10.0, through_eyes={"side": side_camera})
    result = read(table, skeleton)
    # Read together with the front camera's, the wavering strip would pass for blocks coming and going by themselves.
    assert len(result.events) == 3 and all(e.confidence == CONFIRMED and e.flags == [] for e in result.events)
    assert result.notes == []


def test_a_hand_resting_on_the_box_is_not_the_working_hand_and_spoils_nothing():
    path, landed, taken = carries([2.0, 4.0, 6.0], 10.0)
    resting = through((0.0, (0.20, 0.10, 0.10)), (10.0, (0.21, 0.10, 0.10)))  # on the rim of the target compartment
    table = Table(10.0, landed=landed, taken=taken, paths=[path])
    skeleton = tracked(table, {"left": resting, "right": path})
    result = read(table, skeleton)
    assert result.working_hand == "right" and len(result.events) == 3 and all(e.hand == "right" for e in result.events)
    assert result.outcome.value == 3


@pytest.mark.parametrize("known_as", ["left", "unknown"])
def test_a_carry_by_another_hand_is_listed_and_not_counted(known_as):
    # The other hand lies beside the box the whole time. It is tracked along with the first, so it cannot be a piece of it.
    path, landed, taken = carries([2.0, 4.0, 6.0, 8.0], 13.0)
    helper, helped, helper_took = carries([10.5], 13.0, rest=(0.0, -0.24, 0.03))
    table = Table(13.0, landed=landed + helped, taken=taken + helper_took, paths=[path, helper])
    result = read(table, tracked(table, {"right": path, known_as: helper}))
    assert len(result.events) == 5 and result.working_hand == "right"
    other = result.events[-1]
    assert other.hand == (None if known_as == "unknown" else known_as) and other.flags == [] and not other.evidence["counted"]
    assert other.evidence["why_not_counted"] == bbt.OTHER_HAND
    assert result.counts["transfers_in_recording"].value == 4 and any("1 carry was made by another hand" in remark for remark in result.remarks)
    assert result.notes == []
    # What another hand did after the timed part has nothing to do with the score: it stays on the timeline and out of the remarks.
    before = read(table, tracked(table, {"right": path, known_as: helper}), {"trial_start_s": 1.0, "trial_end_s": 9.5})
    assert len(before.events) == 5 and before.outcome.value == 4 and before.notes == before.remarks == []


CHILD_SPAN, ADULT_SPAN = 0.043, 0.077  # spans of a 4-year-old's hand and of the adult's in the demo recordings


def measured(hand: Hand3D, span: float) -> Hand3D:
    """The hand with its size as two cameras measure it: its span wherever it was seen."""
    hand.size_m, hand.size_samples = span, int(hand.present.sum())
    return hand


@pytest.mark.parametrize("cameras, adult_span", [(2, ADULT_SPAN), (1, ADULT_SPAN), (2, 1.2 * CHILD_SPAN)],
                         ids=["adult, two cameras", "adult, one camera", "older child, two cameras"])
def test_an_adult_s_hand_that_carries_while_the_child_s_is_away_is_another_person_s_where_two_cameras_tell(cameras, adult_span):
    # A 4-year-old carries four blocks with the right hand and takes it away. Then another right hand reaches in and carries
    # one, the examiner's say, and leaves. Never in view at once, the two could be one hand lost and found again. Two cameras
    # measure their sizes: an adult's hand is plainly larger than the child's, a hand within a third of its size is not.
    # One camera measures no size, and the other hand's carry is taken for the child's.
    child, child_landed, child_took = carries([2.0, 4.0, 6.0, 8.0], 14.0)
    other, other_landed, other_took = carries([11.0], 14.0, rest=(0.0, -0.24, 0.03))
    away = lambda t: child(t) if t <= 9.3 else None  # noqa: E731
    comes = lambda t: other(t) if 9.6 <= t <= 13.0 else None  # noqa: E731
    table = Table(14.0, landed=child_landed + other_landed, taken=child_took + other_took, paths=[away, comes], cameras=("front", "side")[:cameras])
    skeleton = tracked(table, {"right": away})
    skeleton.hands += tracked(table, {"right": comes}).hands
    if cameras == 2:
        measured(skeleton.hands[0], CHILD_SPAN)
        measured(skeleton.hands[1], adult_span)
    result = read(table, skeleton)
    told_apart = cameras == 2 and adult_span == ADULT_SPAN
    assert [e.time for e in result.events] == pytest.approx([2.0, 4.0, 6.0, 8.0, 11.0], abs=0.02)
    assert result.outcome.value == (4 if told_apart else 5) and result.working_hand_index == 0
    assert [a["by"] for a in result.attempts] == (["patient"] if cameras == 2 else ["unknown"])
    examiners = result.events[-1]
    if told_apart:
        assert not examiners.evidence["counted"] and examiners.evidence["why_not_counted"] == BY_ANOTHER_PERSON
        assert any("1 carry was made by another person's hand" in remark for remark in result.remarks)
    else:
        assert examiners.evidence["counted"] and not any("another" in remark for remark in result.remarks)
    # The hand that did the test is the smaller of the two: nothing to ask.
    assert result.checks == []


WHO = "Two people's hands worked at the box; the larger was taken as the patient's."


@pytest.mark.parametrize("sizes", ["adult and child", "not measured", "child alone"])
def test_an_adult_s_demonstration_longer_than_the_child_s_test_is_for_the_clinician_to_check(sizes):
    # An adult carries five blocks over to show how and takes the hand away; then the child, with the same side's hand,
    # carries three. The hand with the most carries did the test. Where two cameras measured the two hands, that is the
    # larger, while the smaller carried blocks too: who did the test is asked, and the count is an estimate. One camera
    # measures no size, and the two are taken for one hand; nothing is said, nor where one hand did it all.
    shown, shown_landed, shown_took = carries([2.0, 3.5, 5.0, 6.5, 8.0], 16.0)
    tried, tried_landed, tried_took = carries([11.0, 12.5, 14.0], 16.0, rest=(0.0, -0.24, 0.03))
    adult = lambda t: shown(t) if t <= 9.3 else None  # noqa: E731
    child = lambda t: tried(t) if t >= 9.6 else None  # noqa: E731
    cameras = ("front",) if sizes == "not measured" else ("front", "side")
    table = Table(16.0, landed=shown_landed + tried_landed, taken=shown_took + tried_took, paths=[adult, child], cameras=cameras)
    if sizes == "child alone":
        skeleton = tracked(table, {"right": lambda t: adult(t) or child(t)})
        measured(skeleton.hands[0], CHILD_SPAN)
    else:
        skeleton = tracked(table, {"right": adult})
        skeleton.hands += tracked(table, {"right": child}).hands
        if sizes == "adult and child":
            measured(skeleton.hands[0], ADULT_SPAN)
            measured(skeleton.hands[1], CHILD_SPAN)
    result = read(table, skeleton)
    asked = sizes == "adult and child"
    assert [e.time for e in result.events] == pytest.approx([2.0, 3.5, 5.0, 6.5, 8.0, 11.0, 12.5, 14.0], abs=0.02)
    assert result.working_hand_index == 0 and result.outcome.value == (5 if asked else 8)
    assert result.checks == ([f"{WHO} Please check who did the test."] if asked else [])
    assert (WHO in result.outcome.reasons) == asked and result.outcome.status in (ESTIMATED, UNRELIABLE)
    # The counts are of the same hand's carries, and as unsure.
    assert all((WHO in value.reasons) == asked and (value.status != MEASURED or not asked) for value in result.counts.values())
    if asked:
        assert [e.evidence.get("why_not_counted") for e in result.events[5:]] == [BY_ANOTHER_PERSON] * 3
        # The clinician moves the start and end to the child's carries: the hand that did most there did the test. The
        # child's carries count, the adult's do not, and nothing is left to ask.
        moved = read(table, skeleton, {"trial_start_s": 10.0, "trial_end_s": 15.5})
        assert moved.working_hand_index == 1 and moved.outcome.value == 3 and moved.checks == []
        assert [e.evidence.get("why_not_counted") for e in moved.events] == [BY_ANOTHER_PERSON] * 5 + [None] * 3


def test_the_hand_that_did_the_test_is_the_one_that_did_most_in_the_timed_part():
    # An adult carries five blocks to show how, and they are put back. The child then carries four, and the adult's hand,
    # tracked afresh, carries one more midway. Over the whole recording the adult's hand made the most carries, and the
    # last attempt it made begins with its reach for that one; in the minute from there the child's hand made more. The
    # test is the child's: its four carries count, from its own first reach, and nothing is left to ask.
    shown, shown_landed, shown_took = carries([2.0, 3.5, 5.0, 6.5, 8.0], 19.0)
    helped, helped_landed, helped_took = carries([14.0], 19.0)
    tried, tried_landed, tried_took = carries([11.0, 12.5, 16.0, 17.5], 19.0, rest=(0.0, -0.24, 0.03))
    put_back = [(9.4, u, v) for _, u, v in shown_landed]
    demonstrating = lambda t: shown(t) if t <= 9.3 else None  # noqa: E731
    helping = lambda t: helped(t) if 13.0 <= t <= 15.4 else None  # noqa: E731
    child = lambda t: tried(t) if t >= 9.6 else None  # noqa: E731
    table = Table(19.0, landed=shown_landed + helped_landed + tried_landed, taken=shown_took + put_back + helped_took + tried_took,
                  paths=[demonstrating, helping, child])
    skeleton = tracked(table, {"right": demonstrating})
    skeleton.hands += tracked(table, {"right": helping}).hands + tracked(table, {"right": child}).hands
    for hand, span in zip(skeleton.hands, (ADULT_SPAN, ADULT_SPAN, CHILD_SPAN)):
        measured(hand, span)
    result = read(table, skeleton)
    assert result.working_hand_index == 2 and result.outcome.value == 4 and result.checks == []
    assert result.trial.start == pytest.approx(10.0, abs=0.1) and [a["by"] for a in result.attempts] == ["patient"]
    assert [e.evidence.get("why_not_counted") for e in result.events] == [BY_ANOTHER_PERSON] * 5 + [None, None, BY_ANOTHER_PERSON, None, None]
    # A start the clinician sets before the child's first reach does the same.
    assert read(table, skeleton, {"trial_start_s": 9.8}).outcome.value == 4


def test_carries_after_the_end_the_clinician_set_do_not_decide_which_hand_did_the_test():
    # The child carries three blocks between the start and the end the clinician set; then an adult carries four to show
    # how. Only what happened between the two counts toward which hand did the test: the child's.
    tried, tried_landed, tried_took = carries([11.0, 12.5, 14.0], 24.0, rest=(0.0, -0.24, 0.03))
    shown, shown_landed, shown_took = carries([17.0, 18.5, 20.0, 21.5], 24.0)
    child = lambda t: tried(t) if t <= 15.4 else None  # noqa: E731
    adult = lambda t: shown(t) if t >= 15.6 else None  # noqa: E731
    table = Table(24.0, landed=tried_landed + shown_landed, taken=tried_took + shown_took, paths=[child, adult])
    skeleton = tracked(table, {"right": child})
    skeleton.hands += tracked(table, {"right": adult}).hands
    measured(skeleton.hands[0], CHILD_SPAN)
    measured(skeleton.hands[1], ADULT_SPAN)
    result = read(table, skeleton, {"trial_start_s": 10.0, "trial_end_s": 15.5})
    assert result.working_hand_index == 0 and result.outcome.value == 3 and result.checks == []
    assert [e.evidence.get("why_not_counted") for e in result.events] == [None] * 3 + [BY_ANOTHER_PERSON] * 4


def test_a_hand_that_reached_into_the_blocks_in_the_timed_part_did_the_test_though_it_carried_none():
    # An adult carries five blocks to show how. Between the start and the end the clinician set, the child's hand goes
    # into the blocks and moves about there, and carries none over. The hand that worked at the box in the timed part did
    # the test, though the other made every carry of the recording: the count is none, and nothing is asked.
    shown, shown_landed, shown_took = carries([2.0, 3.5, 5.0, 6.5, 8.0], 16.0)
    adult = lambda t: shown(t) if t <= 9.3 else None  # noqa: E731
    child = through((0.0, (0.0, -0.24, 0.03)), (10.5, (0.0, -0.24, 0.03)), (11.0, (-0.08, -0.05, 0.05)), (12.0, (-0.14, 0.03, 0.05)),
                    (13.0, (-0.09, -0.04, 0.05)), (13.5, (0.0, -0.24, 0.03)), (16.0, (0.0, -0.24, 0.03)))
    table = Table(16.0, landed=shown_landed, taken=shown_took, paths=[adult, child])
    skeleton = tracked(table, {"right": adult})
    skeleton.hands += tracked(table, {"right": child}).hands
    measured(skeleton.hands[0], ADULT_SPAN)
    measured(skeleton.hands[1], CHILD_SPAN)
    result = read(table, skeleton, {"trial_start_s": 10.0, "trial_end_s": 15.5})
    assert result.working_hand_index == 1 and result.outcome.value == 0 and result.checks == []
    assert [e.evidence.get("why_not_counted") for e in result.events] == [BY_ANOTHER_PERSON] * 5


def test_where_no_hand_came_over_the_box_in_the_timed_part_the_one_that_did_most_in_the_recording_did_the_test():
    # The right hand carries two blocks and, found again after the tracker lost it, three more; the left hand carries
    # four in between. No hand came over the box between the start and the end the clinician set, after all of it: the
    # right hand, with the most carries in the recording, is the one taken, and followed where it made most of them.
    early, early_landed, early_took = carries([2.0, 3.5], 30.0)
    late, late_landed, late_took = carries([13.0, 14.5, 16.0], 30.0)
    left, left_landed, left_took = carries([6.0, 7.5, 9.0, 10.5], 30.0, rest=(0.0, -0.24, 0.03))
    first = lambda t: early(t) if t <= 4.6 else None  # noqa: E731
    then = lambda t: late(t) if t >= 12.0 else None  # noqa: E731
    table = Table(30.0, landed=early_landed + left_landed + late_landed, taken=early_took + left_took + late_took, paths=[left, first, then])
    skeleton = tracked(table, {"left": left})
    skeleton.hands += tracked(table, {"right": first}).hands + tracked(table, {"right": then}).hands
    result = read(table, skeleton, {"trial_start_s": 20.0, "trial_end_s": 28.0})
    assert (result.working_hand_index, result.working_hand, result.outcome.value) == (2, "right", 0)


def test_the_working_hand_is_named_by_its_place_among_the_tracked_hands():
    path, landed, taken = carries([2.0, 4.0, 6.0], 10.0)
    resting = through((0.0, (0.20, 0.10, 0.10)), (10.0, (0.21, 0.10, 0.10)))
    table = Table(10.0, landed=landed, taken=taken, paths=[path])
    assert read(table, tracked(table, {"left": resting, "right": path})).working_hand_index == 1
    assert read(table, tracked(table, {"right": path, "left": resting})).working_hand_index == 0
    assert read(table, Skeleton3D(time=np.arange(0.0, 10.0, 1.0 / RATE))).working_hand_index is None


def test_a_hand_the_tracker_lost_and_found_again_is_one_hand():
    table, whole = a_test([2.0, 4.0, 6.0, 8.0], 11.0)
    path = table.paths[0]
    first = tracked(table, {"right": path}, lost=((5.0, 11.0),)).hands[0]
    # Found again 0.2 s before the first track ends, and not recognized as a right hand this time.
    again = tracked(table, {"unknown": path}, lost=((0.0, 4.8),)).hands[0]
    result = read(table, Skeleton3D(time=whole.time, hands=[first, again], cameras_used=table.serials))
    assert [e.time for e in result.events] == pytest.approx([2.0, 4.0, 6.0, 8.0], abs=0.02)
    assert all(e.evidence["counted"] and e.flags == [] and e.hand == "right" for e in result.events)
    assert result.working_hand == "right" and not any("could not be located" in reason for reason in result.outcome.reasons)
    # The movement measures follow one of the tracker's two hands, and so only half of the test: that is the one thing to say.
    assert result.notes == [] and len(result.remarks) == 1
    assert "as 2 separate hands" in result.remarks[0] and "2 of the 4 carries" in result.remarks[0]


def test_the_movement_measures_follow_the_piece_of_the_hand_that_did_the_timed_part():
    # One camera follows the hand through a practice run of five carries and, after the blocks are put back and the hand
    # was lost, as another of its hands through the test's three. The two are one hand; the timed part is the test's,
    # and the movement measures follow the piece that made its carries, with nothing to say about the other.
    practice, practice_landed, practice_took = carries([2.0, 3.5, 5.0, 6.5, 8.0], 16.0)
    test, test_landed, test_took = carries([11.0, 12.5, 14.0], 16.0)
    put_back = [(9.4, u, v) for _, u, v in practice_landed]
    first = lambda t: practice(t) if t <= 9.3 else None  # noqa: E731
    then = lambda t: test(t) if t >= 9.6 else None  # noqa: E731
    table = Table(16.0, landed=practice_landed + test_landed, taken=practice_took + put_back + test_took, paths=[first, then], cameras=("front",))
    skeleton = tracked(table, {"right": first})
    skeleton.hands += tracked(table, {"right": then}).hands
    result = read(table, skeleton)
    assert result.trial.start == pytest.approx(10.0, abs=0.1) and result.outcome.value == 3 and result.working_hand_index == 1
    assert result.remarks == ["The recording holds 2 attempts at the test, with the blocks put back in between; attempt 2 is the one reported."]


@pytest.mark.parametrize("known_as", ["unknown", "left"])
def test_a_carry_seen_twice_by_the_tracker_is_one_carry(known_as):
    table, _ = a_test([2.0, 4.0, 6.0], 9.0)
    path = table.paths[0]

    def echo(t: float):
        """The same hand placed at another depth for a moment, as one camera alone can place it."""
        return tuple(np.add(path(t), (0.0, 0.03, 0.12))) if 3.7 <= t <= 4.3 else None

    result = read(table, tracked(table, {"right": path, known_as: echo}))
    assert [e.time for e in result.events] == pytest.approx([2.0, 4.0, 6.0], abs=0.02)
    assert all(e.evidence["counted"] and e.flags == [] for e in result.events) and result.notes == []


def test_two_tracks_followed_at_once_for_long_are_two_hands():
    time = np.arange(0.0, 6.0, 1.0 / RATE)
    # The tracker's hands they are made of: the first two of one size, the third an adult's against a 4-year-old's,
    # all measured by two cameras; the fourth seen by one camera, which measures no size.
    sizes = [(CHILD_SPAN, 200), (1.1 * CHILD_SPAN, 200), (ADULT_SPAN, 200), (np.nan, 0)]
    hands = [Hand3D("unknown", {}, np.zeros((len(time), 21, 3)), np.zeros((len(time), 21)), np.zeros((len(time), 21), np.uint8),
                    np.zeros((len(time), 21), bool), size_m=size, size_samples=n) for size, n in sizes]

    def a_hand(side: str | None, followed: np.ndarray, tracker_hand: int = 0) -> bbt.Tracked:
        track = bbt.Track(np.zeros(len(time), int), np.full(len(time), np.nan), np.full((len(time), 2, 3), np.nan),
                          np.where(followed, tracker_hand, -1), np.zeros(len(time), bool))
        return bbt.Tracked(track, [], side)

    early, late, throughout = a_hand("right", time < 3.0), a_hand(None, time > 2.5), a_hand(None, time >= 0.0)
    assert bbt.one_hand(early, late, time, hands)  # together for half a second: lost and found again
    assert not bbt.one_hand(early, throughout, time, hands)  # together for three seconds
    assert not bbt.one_hand(early, a_hand("left", time > 4.0), time, hands)  # never together, but a left and a right hand
    # Never together and of no known side, but plainly two people's hands; one of about the same size, or of no measured size, can be the same hand.
    assert not bbt.one_hand(early, a_hand(None, time > 4.0, 2), time, hands)
    assert bbt.one_hand(early, a_hand(None, time > 4.0, 1), time, hands) and bbt.one_hand(early, a_hand(None, time > 4.0, 3), time, hands)


def test_a_fast_first_reach_seen_thirty_times_a_second_is_followed_from_where_the_hand_set_off():
    # The hand sets off at 1.45 s and is over the blocks a tenth of a second later: at thirty samples a second, more
    # than a palm's length from one sample to the next. That is one hand moving fast, not another hand.
    path, landed, taken = carries([2.0, 4.0, 6.0], 9.0, sets_off_at=1.45)
    table = Table(9.0, landed=landed, taken=taken, paths=[path])
    skeleton = tracked(table, {"right": path})
    hand = skeleton.hands[0]
    hand.xyz[1::2], hand.state[1::2] = np.nan, MISSING
    result = read(table, skeleton)
    assert result.trial.start == pytest.approx(1.45, abs=0.15) and "already on its way" not in result.trial.start_rule
    assert result.outcome.value == 3


@pytest.mark.parametrize("sizes", [None, (CHILD_SPAN, ADULT_SPAN), (ADULT_SPAN, CHILD_SPAN)],
                         ids=["not measured", "a child's and an adult's", "an adult's and a child's"])
def test_a_block_put_in_by_another_hand_is_not_called_tossed(sizes):
    # After two carries the hand stays at the heap. Someone else then reaches into the target compartment from its long
    # side, and where two cameras measured the hands as a child's and an adult's, it is said to be another person. Where
    # the hand that made the carries is the adult's, the smaller hand worked at the box too: who did the test is asked.
    path, landed, taken = carries([2.0, 4.0], 12.0, afterward=(-0.12, 0.05, 0.05))
    other = through((6.0, (0.15, -0.24, 0.20)), (6.6, (0.15, -0.05, 0.08)), (7.2, (0.15, -0.24, 0.20)))
    table = Table(12.0, landed=landed + [(6.7, 0.16, 0.0)], taken=taken, paths=[path, other])
    skeleton = tracked(table, {"right": path, "left": other})
    for hand, span in zip(skeleton.hands, sizes or ()):
        measured(hand, span)
    result = read(table, skeleton)
    assert len(result.events) == 3 and result.working_hand == "right"
    put_in = result.events[-1]
    assert put_in.evidence["why_not_counted"] == (BY_ANOTHER_PERSON if sizes else bbt.OTHER_HAND) and put_in.flags == []
    assert put_in.hand == "left" and not put_in.evidence["counted"]
    # The tracker's hand that reached in is written with the event, as task.json holds it.
    assert json.loads(json.dumps(put_in.evidence))["tracker_hand"] == 1
    assert result.counts["fingertips_did_not_cross"].value == 0 and result.counts["transfers_in_recording"].value == 2
    asked = sizes == (ADULT_SPAN, CHILD_SPAN)
    assert result.checks == ([f"{WHO} Please check who did the test."] if asked else []) and (WHO in result.outcome.reasons) == asked


def test_a_hand_of_unknown_side_still_does_the_test():
    path, landed, taken = carries([2.0, 4.0], 7.0)
    table = Table(7.0, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"unknown": path}))
    assert len(result.events) == 2 and result.working_hand is None and all(e.hand is None and e.evidence["counted"] for e in result.events)


def test_one_fingertip_jumping_across_for_a_frame_is_not_a_carry():
    path, landed, taken = carries([2.0, 6.0], 9.0)
    table = Table(9.0, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}, jump=(5.55, 0, 0.20)))  # the thumb tip, while the hand is at the heap
    assert len(result.events) == 2


def test_a_trip_that_the_box_does_not_bear_out_is_no_carry():
    # After two carries the hand stays at the heap, and the table shows its arm there. For a tenth of a second
    # the tracker still has the hand over the other compartment, as it does when it mistakes blocks for fingers.
    path, landed, taken = carries([2.0, 4.0], 9.0, afterward=(-0.12, 0.05, 0.05))
    table = Table(9.0, landed=landed, taken=taken, paths=[path])
    astray = lambda t: (0.12, 0.0, 0.06) if 6.0 <= t <= 6.1 else path(t)  # noqa: E731
    result = read(table, tracked(table, {"right": astray}))
    assert [e.time for e in result.events] == pytest.approx([2.0, 4.0], abs=0.02) and result.counts["transfers_in_recording"].value == 2


def test_an_arm_comes_when_the_opening_first_shows_something_its_size():
    times = np.arange(12) * 0.1
    fingers, arm = 0.0005, 0.005  # of a hand waiting on the rim; of one reaching in
    above = np.array([0.0, 0.0, fingers, fingers, fingers, arm, arm, 0.0, 0.0, arm, arm, 0.0])
    assert bbt.reached_in(times, above, None) == pytest.approx((0.4, 0.5))  # not when the fingers came
    assert bbt.reached_in(times, above, 0.95) == pytest.approx((0.8, 0.9))  # the visit going on at that time
    assert bbt.reached_in(times, np.full(12, fingers), None) is None  # fingers only: no arm ever came
    assert bbt.reached_in(times, np.full(12, arm), None) is None  # an arm from the first look on: it was not seen coming
    assert bbt.reached_in(times, np.concatenate([[np.nan], above[1:]]), 0.5) == pytest.approx((0.4, 0.5))
    # Looks that show nothing do not end a visit, and the arm came some time after the last look that showed the opening without it.
    unseen = np.array([0.0, 0.0, np.nan, np.nan, arm, arm, np.nan, arm, 0.0, 0.0, 0.0, 0.0])
    assert bbt.reached_in(times, unseen, None) == pytest.approx((0.1, 0.4)) and bbt.reached_in(times, unseen, 0.7) == pytest.approx((0.1, 0.4))
    assert bbt.reached_in(times, np.concatenate([[np.nan, np.nan], above[5:]]), None) is None  # not seen before the arm was there


def test_something_over_an_opening_is_seen_missed_or_cannot_be_told():
    times = np.arange(10) * 0.1
    above = np.array([0.0, 0.0, 0.0, 0.0004, 0.0006, 0.0, 0.0002, 0.0, 0.0, 0.0])  # the last of them less than depth noise can show
    in_view = np.array([True] * 8 + [False] * 2)
    assert bbt.reached_over(times, above, in_view, 0.32, 0.38) is True  # the looks on either side of a moment between two looks
    assert bbt.reached_over(times, above, in_view, 0.52, 0.68) is False
    assert bbt.reached_over(times, above, in_view, 0.72, 0.85) is None  # out of view at the look after
    assert bbt.reached_over(times[:0], above[:0], in_view[:0], 0.1, 0.2) is None


def test_a_trip_the_box_shows_no_arm_for_counts_when_its_block_arrives():
    # A hand that brings its fingertips only just over, beside the wall, shows next to nothing above the opening:
    # here the table shows no arm at all. The block it lets go of is still seen to land.
    path, landed, taken = carries([2.0, 4.0], 7.0)
    table = Table(7.0, landed=landed, taken=taken)
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 1.0})
    assert [e.time for e in result.events] == pytest.approx([2.0, 4.0], abs=0.02)
    assert all(e.confidence == CONFIRMED and e.evidence["counted"] and e.evidence["block_arrived"] for e in result.events)
    # The same trips with no block arriving: nothing at the box says that the hand was ever there.
    table = Table(7.0, taken=taken)
    assert read(table, tracked(table, {"right": path}), {"trial_start_s": 1.0}).events == []


def test_an_empty_hand_lifted_away_over_the_other_compartment_passes_for_a_carry():
    # After two carries the hand goes back to the heap and is then lifted away high over the other compartment, holding
    # nothing, until it is out of view, as a hand may be once the test is over. Its arm is over that opening as on a
    # carry, and no block arrives: it is taken for a carry whose block was not seen to land, a limit of the method.
    path, landed, taken = carries([2.0, 4.0], 9.0, afterward=(-0.12, 0.05, 0.05))
    lift = through((6.0, (-0.12, 0.05, 0.05)), (6.5, (0.10, 0.05, 0.40)), (6.8, (0.12, 0.05, 0.45)))
    lifted = lambda t: path(t) if t < 6.0 else lift(t)  # noqa: E731
    table = Table(9.0, landed=landed, taken=taken, paths=[lifted])
    result = read(table, tracked(table, {"right": lifted}), rules={"bbt_seconds": 3.5})
    *carried, empty = result.events
    assert [e.time for e in carried] == pytest.approx([2.0, 4.0], abs=0.02) and result.outcome.value == 2
    assert empty.time > result.trial.end and empty.confidence == SINGLE and empty.evidence["block_arrived"] is False
    assert empty.evidence["why_not_counted"] == bbt.AFTER_END and result.counts["transfers_in_recording"].value == 3
    # Within the timed part it is counted.
    assert read(table, tracked(table, {"right": lifted}), {"trial_start_s": 0.5, "trial_end_s": 8.5}).outcome.value == 3


def test_a_carry_made_across_a_gap_in_the_recording_is_counted_and_what_was_not_recorded_is_not_read():
    # No frames from 5.13 to 6.35 s. The hand is over the blocks before the gap and over the other compartment after it.
    crossings, gap = [2.0, 4.0, 6.0, 8.0], (5.13, 6.35)
    path, landed, taken = carries(crossings, 11.0)
    table = Table(11.0, landed=landed, taken=taken, paths=[path], no_frames=[gap])
    result = read(table, tracked(table, {"right": path}, lost=(gap,)), {"trial_start_s": 1.0, "trial_end_s": 10.5})
    assert len(result.events) == 4 and result.outcome.value == 4
    across = result.events[2]
    assert across.earliest <= gap[0] + bbt.READ_STEP_S and across.latest >= gap[1] and across.earliest < across.time < across.latest
    assert across.confidence == CONFIRMED and across.evidence["timed_by"] == "middle of the time the fingertips were not tracked"
    # For the time without frames neither compartment is reported as free or reached into.
    for site in (0, 1):
        during = {state for a, b, state in result.site_states[site] if a < gap[1] - 0.2 and b > gap[0] + 0.2}
        assert during == {bbt.UNKNOWN}
    assert len(result.apparatus["placements"]) == 1 and not any("box" in text for text in result.notes + result.outcome.reasons)
    # One carry at most fits into what is missing, at this hand's pace of one in two seconds. (Looks within a step of the last frame
    # before the gap and of the first after it are still looks at something: 1.1 of the 1.2 s are reported.)
    assert result.outcome.status == ESTIMATED and any("no frames for 1.1 s of the timed part" in reason for reason in result.outcome.reasons)
    assert not any("could not be located" in reason for reason in result.outcome.reasons)  # the gap is reported once, not again as time without the hand


def test_one_camera_losing_frames_while_the_other_goes_on_loses_no_carry():
    # The camera that reads the compartments has no frames from 5.13 to 6.35 s; the other one, and the hand tracker, go on.
    crossings, gap = [2.0, 4.0, 6.0, 8.0], (5.13, 6.35)
    path, landed, taken = carries(crossings, 11.0)
    table = Table(11.0, landed=landed, taken=taken, paths=[path], no_frames={"front": [gap]})
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 1.0}, rules={"bbt_seconds": 9.5})
    assert [e.time for e in result.events] == pytest.approx(crossings, abs=0.02) and all(e.confidence == CONFIRMED for e in result.events)
    # The other camera still sees whatever is above the openings; what lies in them cannot be read meanwhile.
    during = {state for site in (0, 1) for a, b, state in result.site_states[site] if a < gap[1] - 0.2 and b > gap[0] + 0.2}
    assert during == {bbt.UNKNOWN, bbt.REACHED_INTO}
    assert result.outcome.value == 4 and result.outcome.status == MEASURED and result.outcome.reasons == [] and result.notes == []


def test_gaps_in_the_recording_that_more_than_one_carry_fits_into_make_the_count_unreliable():
    crossings, gaps = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0], [(4.63, 5.52), (8.63, 9.52), (10.63, 11.52)]
    path, landed, taken = carries(crossings, 15.0)
    table = Table(15.0, landed=landed, taken=taken, paths=[path], no_frames=gaps)
    result = read(table, tracked(table, {"right": path}, lost=tuple(gaps)), {"trial_start_s": 1.0, "trial_end_s": 14.0})
    assert result.outcome.value == 6 and result.outcome.status == UNRELIABLE
    assert any("The recording holds no frames for 2." in reason for reason in result.outcome.reasons)
    # With the start taken from the first reach, the gaps still come first, as what makes the count unreliable.
    found = read(table, tracked(table, {"right": path}, lost=tuple(gaps)), rules={"bbt_seconds": 13.0})
    assert found.trial.start_source == "auto" and found.outcome.status == UNRELIABLE
    assert found.outcome.reasons[0].startswith("The recording holds no frames for 2.") and "start signal" in found.outcome.reasons[1]
    # Frames lost outside the timed part take nothing from the count.
    over = read(table, tracked(table, {"right": path}, lost=tuple(gaps)), {"trial_start_s": 1.0}, rules={"bbt_seconds": 3.5})
    assert over.outcome.value == 2 and over.outcome.status == MEASURED and over.outcome.reasons == []


def test_a_block_that_arrived_while_nothing_was_recorded_is_counted_as_inferred():
    # No frames from 5.3 to 6.95 s: the third carry is made and the hand is back over the blocks when the frames go on.
    gap = (5.3, 6.95)
    path, landed, taken = carries([2.0, 4.0, 6.0, 8.0], 11.0)
    table = Table(11.0, landed=landed, taken=taken, paths=[path], no_frames=[gap])
    result = read(table, tracked(table, {"right": path}, lost=(gap,)), {"trial_start_s": 1.0, "trial_end_s": 10.5})
    assert len(result.events) == 4 and result.outcome.value == 4 and result.outcome.status == ESTIMATED
    unseen = result.events[2]
    assert unseen.flags == [bbt.NOT_SEEN_CROSSING] and unseen.confidence == INFERRED and unseen.evidence["counted"]
    assert unseen.evidence["reached_into"] is None and unseen.earliest <= gap[0] + bbt.READ_STEP_S and unseen.latest >= gap[1] - bbt.READ_STEP_S
    assert any("1 of the 4 carries is a block that arrived without the hand being seen to carry it over" in reason and "out of sight" in reason
               for reason in result.outcome.reasons)
    assert not any("not counted" in note for note in result.notes)


def test_a_hand_that_dips_into_the_compartment_twice_made_one_carry():
    # The hand lets go of its block at 4.5 s, draws back over the far wall for half a second and comes down again to push
    # the block aside, before it goes back for the next one.
    waypoints = [(0.0, REST), (3.0, REST), (3.55, (-0.10, 0.0, 0.05)), (3.85, (-0.06, 0.0, 0.26)), (4.15, (0.06, 0.0, 0.26)), (4.45, (0.10, 0.0, 0.06)),
                 (4.6, (0.10, 0.0, 0.06)), (4.8, (0.16, 0.20, 0.30)), (5.3, (0.16, 0.20, 0.30)), (5.5, (0.10, 0.0, 0.06)), (5.8, (0.10, 0.0, 0.06)),
                 (6.2, (0.0, 0.0, 0.26)), (6.8, (-0.10, 0.0, 0.05)), (9.0, (-0.10, 0.0, 0.05))]
    path = through(*waypoints)
    # One block arrives; the second visit pushes it 6 cm along: it lies elsewhere afterward, which shows as a patch that rose.
    table = Table(9.0, landed=[(4.5, 0.10, 0.0), (5.6, 0.16, 0.0)], taken=[(3.6, -0.10, 0.0), (5.6, 0.10, 0.0)], paths=[path])
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 1.0, "trial_end_s": 8.5})
    assert [e.time for e in result.events] == pytest.approx([4.0], abs=0.02)
    assert result.outcome.value == 1 and result.events[0].confidence == CONFIRMED and result.notes == []


@pytest.mark.parametrize("swing_m, per_second", [(0.03, 4.0), (0.05, 2.0), (0.08, 1.0)])
def test_a_hand_that_trembles_over_the_partition_with_its_block_made_one_carry(swing_m, per_second):
    # The hand fetches a block, holds it over the partition for two seconds while it swings to either side of it,
    # puts the block down at 5.5 s and goes back to rest.
    held = lambda t: (swing_m * np.sin(2 * np.pi * per_second * (t - 3.0)), 0.0, 0.26)  # noqa: E731
    fetch = through((0.0, REST), (2.0, REST), (2.55, (-0.10, 0.0, 0.05)), (3.0, held(3.0)))
    put_down = through((5.0, held(5.0)), (5.5, (0.10, 0.0, 0.06)), (6.0, (0.0, 0.0, 0.26)), (7.0, REST), (9.0, REST))
    path = lambda t: fetch(t) if t < 3.0 else held(t) if t < 5.0 else put_down(t)  # noqa: E731
    table = Table(9.0, landed=[(5.55, 0.10, 0.0)], taken=[(2.6, -0.10, 0.0)], paths=[path])
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 1.0}, rules={"bbt_seconds": 7.5})
    assert len(result.events) == 1 and result.outcome.value == 1 and result.outcome.status == MEASURED
    carry = result.events[0]
    assert carry.confidence == CONFIRMED and carry.evidence["block_arrived"] and carry.evidence["returned_s"] is None


def test_a_hand_never_seen_down_at_the_blocks_is_still_counted_by_its_blocks():
    # The tracker never has the fingertips lower than the top of the partition while they are on the side of the blocks
    # (as when all it finds of a hand buried in the heap is one finger sticking up). No trip can be made out for certain.
    path, landed, taken = carries([2.0, 4.0, 6.0], 9.0)
    table = Table(9.0, landed=landed, taken=taken, paths=[path])

    def as_tracked(t: float):
        at = path(t)
        return at if at is None or at[0] > 0 else (at[0], at[1], max(at[2], MadeUpBox().partition + 0.03))

    result = read(table, tracked(table, {"right": as_tracked}), {"trial_start_s": 1.0, "trial_end_s": 8.5})
    # Each block was seen to arrive with an arm reaching in: three carries, marked as counted on the blocks.
    assert result.outcome.value == 3 and all(e.flags == [bbt.NOT_SEEN_CROSSING] and e.evidence["counted"] for e in result.events)
    assert any("3 of the 3 carries are blocks that arrived without the hand being seen to carry them over" in reason for reason in result.outcome.reasons)


def test_a_hand_lost_among_the_blocks_between_two_carries_made_two():
    # The tracker loses the hand each time it goes back to the heap and finds it again over the other compartment.
    path, landed, taken = carries([2.0, 4.0, 6.0], 9.0)
    at_the_heap = ((2.6, 4.12), (4.6, 6.12))
    table = Table(9.0, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}, lost=at_the_heap), {"trial_start_s": 1.0, "trial_end_s": 8.5})
    # The box shows the arm back over the blocks in between: three trips, the later two timed between that and the fingertips' return.
    assert [e.time for e in result.events] == pytest.approx([2.0, 4.0, 6.0], abs=0.1) and result.outcome.value == 3
    assert all(e.evidence["hand_crossed"] and e.confidence == CONFIRMED and e.flags == [] for e in result.events)
    assert [e.evidence["timed_by"].startswith("middle") for e in result.events] == [False, True, True]
    # Where no camera sees over the blocks, the box cannot show that the hand went back. The carries are still counted:
    # each block is seen to arrive with an arm reaching in, and is counted as that.
    hidden = Table(9.0, landed=landed, taken=taken, paths=[path], hidden=lambda u, v: (u < -0.01) & (u > -0.25) & (np.abs(v) < 0.12))
    result = read(hidden, tracked(hidden, {"right": path}, lost=at_the_heap), {"trial_start_s": 1.0, "trial_end_s": 8.5})
    assert result.outcome.value == 3 and [bbt.NOT_SEEN_CROSSING in e.flags for e in result.events] == [False, True, True]
    assert all(e.evidence["counted"] and e.evidence["block_arrived"] for e in result.events)


def test_a_block_put_in_by_an_arm_that_is_not_tracked_is_not_called_tossed():
    # As above, but the tracker reports the other hand nowhere: the box alone shows its arm over the compartment.
    path, landed, taken = carries([2.0, 4.0], 12.0, afterward=(-0.12, 0.05, 0.05))
    other = through((6.0, (0.15, -0.24, 0.20)), (6.6, (0.15, -0.05, 0.08)), (7.2, (0.15, -0.24, 0.20)))
    table = Table(12.0, landed=landed + [(6.7, 0.16, 0.0)], taken=taken, paths=[path, other])
    result = read(table, tracked(table, {"right": path}))
    put_in = result.events[-1]
    assert len(result.events) == 3 and put_in.evidence["why_not_counted"] == bbt.OTHER_HAND and put_in.flags == []
    assert put_in.hand is None and not put_in.evidence["counted"]
    assert result.counts["fingertips_did_not_cross"].value == 0 and result.outcome.value == 2


def test_one_camera_lowers_the_trust_and_is_a_reason_where_nothing_else_is():
    table, skeleton = a_test([2.0, 4.0], 7.0, cameras=("front",))
    result = read(table, skeleton, {"trial_start_s": 1.0, "trial_end_s": 6.0})
    assert result.outcome.value == 2 and result.outcome.status == ESTIMATED
    # Nothing else makes this count an estimate, so its reason is the single camera, and no note repeats it.
    assert result.outcome.reasons == [bbt.ONE_CAMERA] and result.notes == []
    # A count that is an estimate for its start already leaves the single camera to the quality panel, which says it of
    # the whole recording.
    found = read(table, skeleton, rules={"bbt_seconds": 5.0})
    assert found.trial.start_source == "auto" and found.outcome.status == ESTIMATED and bbt.ONE_CAMERA not in found.outcome.reasons


def test_a_test_already_under_way_when_the_recording_begins():
    path, landed, taken = carries([2.0, 4.0, 6.0], 9.0)
    late = lambda t: path(t + 1.7)  # noqa: E731  the recording begins with the hand in the heap
    table = Table(7.3, landed=[(t - 1.7, u, v) for t, u, v in landed], taken=[(t - 1.7, u, v) for t, u, v in taken], paths=[late])
    result = read(table, tracked(table, {"right": late}))
    assert len(result.events) == 3 and result.trial.start == 0.0 and "beginning of its first reach was not seen" in result.trial.start_rule
    assert result.outcome.status == UNRELIABLE and any("begun before" in reason for reason in result.outcome.reasons)


ON_THE_RIM = (-0.13, 0.115, 0.11)  # on the long wall of the source compartment, fingers over its opening
OVER_THE_BLOCKS = (-0.13, 0.03, 0.11)  # held over the middle of the source compartment


@pytest.mark.parametrize("waiting_at, rule", [(ON_THE_RIM, "set off for its first reach"), (OVER_THE_BLOCKS, "left the place where it had been resting")])
def test_a_hand_waiting_at_the_box_starts_the_test_when_it_first_moves(waiting_at, rule):
    # On the rim, what the box shows of the hand is its fingers, and its arm comes over the blocks when it reaches
    # in. A hand held over the blocks has its arm there from the first frame, so no arrival separates its reach from its wait.
    path, landed, taken = carries([3.0, 5.0], 8.0, rest=waiting_at)
    table = Table(8.0, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}))
    # It left its place at 2.0 s, and was seen there for two seconds before.
    assert result.trial.start == pytest.approx(2.0, abs=0.08) and result.trial.start_span[0] <= result.trial.start <= result.trial.start_span[1]
    assert rule in result.trial.start_rule
    assert len(result.events) == 2 and not any("begun before" in reason for reason in result.outcome.reasons)


def test_a_reach_too_slow_for_its_speed_to_tell_begins_where_the_hand_left_its_place():
    # Seven seconds from the resting place to the first block, 30 cm away: 4 cm/s, no faster than a resting palm can seem to be.
    path, landed, taken = carries([9.45, 11.45], 14.0, sets_off_at=2.0)
    table = Table(14.0, landed=landed, taken=taken, paths=[path])
    result = read(table, tracked(table, {"right": path}), rules={"bbt_seconds": 10.0})
    # At that speed it is a centimeter from its place after a quarter of a second and two after half a second.
    assert result.trial.start == pytest.approx(2.35, abs=0.15) and result.trial.start_span[0] >= 2.0 and result.trial.start_span[1] <= 2.6
    assert "set off for its first reach" in result.trial.start_rule and "already on its way" not in result.trial.start_rule
    assert result.outcome.value == 2


def test_a_hand_that_swings_out_and_turns_toward_the_blocks_set_off_where_it_turned():
    # The hand comes into view beside the box, moving away from it; at 1.5 s it turns and comes for the first block without a halt.
    pick = (-0.10, -0.08, 0.05)
    waypoints = [(1.0, (-0.20, 0.30, 0.15)), (1.5, (-0.38, 0.38, 0.15)), (2.55, pick), (2.85, (-0.06, 0.0, 0.26)), (3.15, (0.06, 0.0, 0.26)),
                 (3.45, (0.10, -0.08, 0.06)), (3.75, (0.0, 0.0, 0.26)), (4.2, REST), (7.0, REST)]
    path = through(*waypoints)
    table = Table(7.0, landed=[(3.5, 0.10, -0.08)], taken=[(2.6, -0.10, -0.08)], paths=[path])
    result = read(table, tracked(table, {"right": path}), rules={"bbt_seconds": 4.0})
    assert result.outcome.value == 1 and result.trial.start == pytest.approx(1.5, abs=0.1)
    assert result.trial.start_span[0] < result.trial.start_span[1] and "already on its way" not in result.trial.start_rule
    # Had it first been seen after the turn, the reach would have been under way already, and the rule says that.
    late = through(*[(1.7, path(1.7))] + waypoints[2:])
    result = read(table, tracked(table, {"right": late}), rules={"bbt_seconds": 4.0})
    assert result.trial.start == pytest.approx(1.7, abs=0.03) and "already on its way when it came into view" in result.trial.start_rule


def test_a_hand_that_only_lies_on_the_box_makes_no_trial():
    waiting = through((0.0, ON_THE_RIM), (6.0, ON_THE_RIM))
    table = Table(6.0, paths=[waiting])
    result = read(table, tracked(table, {"right": waiting}))
    assert result.events == [] and result.trial.status == "not found"


def test_a_shift_in_the_track_of_the_resting_hand_is_not_its_setting_off():
    table, _ = a_test([2.0, 4.0], 7.0)
    # Until 0.6 s the tracker places the resting hand 4 cm farther from the blocks than it then turns out to lie.
    skeleton = tracked(table, {"right": table.paths[0]}, off_until=(0.6, (0.03, 0.03, 0.0)))
    result = read(table, skeleton)
    assert result.trial.start == pytest.approx(1.0, abs=0.08)


def test_a_table_where_nothing_reaches_for_the_blocks_has_no_trial():
    table = Table(6.0)
    result = read(table, Skeleton3D(time=np.arange(0.0, 6.0, 1.0 / RATE)))
    assert result.events == [] and result.trial.status == "not found" and result.trial.start is None
    assert result.outcome.value is None and result.outcome.status == "unavailable"
    # The counts of the timed part have no value either, for the same reason; the whole recording is still counted.
    no_start = Value.missing("blocks", result.outcome.reasons[0])
    assert result.counts == {"transfers_in_recording": Value(0.0, "blocks"), "fingertips_did_not_cross": no_start, "single_channel": no_start}
    assert result.outcome_label == "Blocks in 60 s"


def practice_then_test(put_back: bool):
    """Three carries for practice, a pause in which someone clears the target compartment or not, then four more."""
    practice, landed, taken = carries([2.0, 4.0, 6.0], 9.0)
    for_real, landed_again, taken_again = carries([12.0, 14.0, 16.0, 18.0], 21.0)
    path = lambda t: practice(t) if t < 9.0 else for_real(t)  # noqa: E731
    clearing = through((7.8, (0.13, -0.24, 0.20)), (8.2, (0.13, -0.02, 0.08)), (9.0, (0.13, -0.02, 0.08)), (9.4, (0.13, -0.24, 0.20)))  # the examiner's arm
    if put_back:
        taken, landed = taken + [(8.6, u, v) for _, u, v in landed], landed + [(9.0, u, v) for _, u, v in taken]
    table = Table(21.0, landed=landed + landed_again, taken=taken + taken_again, paths=[path, clearing])
    return table, tracked(table, {"right": path})


def test_a_practice_run_that_was_cleared_away_is_an_attempt_of_its_own():
    result = read(*practice_then_test(put_back=True), rules={"bbt_seconds": 9.0})
    assert len(result.events) == 7 and result.counts["transfers_in_recording"].value == 7
    # The test is the second attempt: it begins with the reach at 11.0 s and holds the four carries after it.
    assert result.trial.start == pytest.approx(11.0, abs=0.08) and result.outcome.value == 4
    practice, scored = result.attempts
    assert practice["start"] == pytest.approx(1.0, abs=0.08) and 8.6 < practice["end"] < 10.0 and practice["status"] == "stopped early"
    assert practice["progress"].startswith("3 blocks carried") and scored["start"] == result.trial.start and scored["progress"] == result.trial.progress
    # That the recording holds another attempt cannot change the score: a remark.
    assert any("holds 2 attempts" in remark and "attempt 2 is the one reported" in remark for remark in result.remarks)
    assert not any("attempts" in note for note in result.notes)
    # The clinician may still take the first one.
    chosen = read(*practice_then_test(put_back=True), {"trial_start_s": 1.0, "trial_end_s": 8.0}, rules={"bbt_seconds": 9.0})
    assert chosen.outcome.value == 3 and any("holds 2 attempts" in remark and "reported" not in remark for remark in chosen.remarks)


def test_carries_with_a_pause_between_them_are_one_attempt_while_the_blocks_stay_where_they_are():
    result = read(*practice_then_test(put_back=False), rules={"bbt_seconds": 30.0})
    assert result.trial.start == pytest.approx(1.0, abs=0.08) and result.outcome.value == 7 and len(result.attempts) == 1
    assert not any("attempts" in text for text in result.notes + result.remarks)


def test_a_single_block_gone_from_view_is_no_clearing_away():
    empty, one, two = np.zeros((12, 12), np.float32), with_block(0, 0), with_block(6, 6, with_block(0, 0))
    two_visits = "ffffrrrrffffrrrrffff"  # something arrives in the first, something goes in the second
    came, went = bbt.read_changes(*looks(two_visits, {6: two, 14: empty}), CELL)
    assert came.arrived and not came.emptied and went.emptied
    # The compartment held only one block: it may have been knocked out of sight. With two, one of which stays, it is not emptied.
    assert not bbt.read_changes(*looks(two_visits, {6: one, 14: empty}), CELL)[-1].emptied
    assert not bbt.read_changes(*looks(two_visits, {6: two, 14: one}), CELL)[-1].emptied
    # Emptied means back to what it held at the first reading, whatever that was.
    assert bbt.read_changes(*looks(two_visits, {0: one, 6: with_block(0, 6, two), 14: one}), CELL)[-1].emptied


def test_a_box_pushed_during_the_test_is_followed_and_reported():
    crossings = [2.0, 4.0, 6.0, 12.0, 14.0, 16.0]
    path, landed, taken = carries(crossings, 19.0)
    box = MadeUpBox()

    def pose(t: float) -> MadeUpBox:  # pushed 3.6 cm between 9.0 and 9.3 s
        slid = float(np.clip((t - 9.0) / 0.3, 0.0, 1.0))
        return replace(box, center=(box.center[0] + 0.03 * slid, box.center[1] - 0.02 * slid))

    table = Table(19.0, box, landed=landed, taken=taken, paths=[path], pose=pose)
    result = read(table, tracked(table, {"right": path}), locate_afresh=True)
    assert [e.time for e in result.events] == pytest.approx(crossings, abs=0.02)
    assert all(e.confidence == CONFIRMED and e.evidence["counted"] for e in result.events)
    first, second = result.apparatus["placements"]
    assert first["from_s"] is None and first["until_s"] == pytest.approx(9.1, abs=0.15) and second["until_s"] is None
    # Not before its walls were within a wall's thickness of where they came to rest: the long walls, which had 34 mm to go, from 9.19 s on.
    assert 9.19 <= second["from_s"] <= 9.0 + bbt.RELOCATE_S
    assert np.hypot(first["center"][0] - box.center[0], first["center"][1] - box.center[1]) < CELL
    assert np.hypot(second["center"][0] - box.center[0] - 0.03, second["center"][1] - box.center[1] + 0.02) < CELL
    assert result.apparatus["center"] == first["center"]
    assert any("moved by about 4 cm at around 9 s" in note for note in result.notes)
    # While the box was on its way, the compartments could not be read, and the timeline says so.
    for site in (0, 1):
        assert [bbt.UNKNOWN] == [state for a, b, state in result.site_states[site] if a < second["from_s"] and b > first["until_s"]]


def test_one_wall_found_out_of_place_is_not_a_box_that_moved():
    def camera(t, u, v, h):
        """Between 5 and 6 s, half of one end wall reads as low as the floor: an arm in the way of the only camera that sees it."""
        box = MadeUpBox()
        misread = (5.0 <= t <= 6.0) & (np.abs(u + box.length / 2) <= box.thickness) & (v > 0) & (v < box.width / 2)
        return np.where(misread, box.floor, h)

    table, skeleton = a_test([2.0, 4.0, 7.0], 10.0, through_eyes={"front": camera, "side": camera})
    result = read(table, skeleton, {"trial_start_s": 1.0, "trial_end_s": 9.0})
    assert len(result.apparatus["placements"]) == 1 and result.notes == []
    assert len(result.events) == 3 and all(e.confidence == CONFIRMED for e in result.events)
    assert not any("box" in reason for reason in result.outcome.reasons)


def test_a_box_taken_away_ends_the_reading_and_is_reported():
    path, landed, taken = carries([2.0, 4.0], 12.0)
    box = MadeUpBox()
    table = Table(12.0, box, landed=landed, taken=taken, paths=[path], pose=lambda t: box if t < 6.0 else replace(box, partition=None, wall=0.0, floor=0.0, heap=0.0))
    result = read(table, tracked(table, {"right": path}), {"trial_start_s": 1.0, "trial_end_s": 11.0})
    assert len(result.events) == 2 and result.outcome.value == 2 and result.outcome.status == UNRELIABLE
    assert any("From 6 s on the box could not be made out" in note for note in result.notes)
    assert any("could not be made out for 5.0 s" in reason for reason in result.outcome.reasons)
    # The hand was tracked all along: only the box is reported missing.
    assert not any("fingertips could not be located" in reason for reason in result.outcome.reasons)
    # Had the test been over by then, there would be nothing to say.
    over = read(table, tracked(table, {"right": path}), {"trial_start_s": 1.0, "trial_end_s": 5.5})
    assert over.outcome.value == 2 and not any("could not be made out" in text for text in over.notes + over.outcome.reasons)


def test_the_result_can_be_written_as_json():
    import json

    table, skeleton = a_test([2.0, 4.0], 7.0)
    result = read(table, skeleton)
    assert json.loads(json.dumps(result.to_dict(), allow_nan=False))["task"] == "BBT"
