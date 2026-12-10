"""The Functional Dexterity Test reader, on made-up inputs for which the answer is known.

Nothing here reads a recording. The board finder gets height maps and flattened
views drawn from a known board. The peg reader gets views with the colors and
heights measured on the demo board. The part that turns readings into events, a
trial and a score gets scripted readings together with a scripted hand.
"""

import warnings

import numpy as np
import pytest

from ue_assess import measures
from ue_assess.model import CONFIRMED, ESTIMATED, INFERRED, MEASURED, SINGLE, UNAVAILABLE, UNRELIABLE, Event, Value
from ue_assess.pose.fuse import MISSING, ONE_VIEW, SIZE_SAMPLES, TWO_VIEWS, Hand3D, Skeleton3D
from ue_assess.tasks import AFTER_END, BEFORE_START, BY_ANOTHER_PERSON, count_label, fdt
from ue_assess.tasks.fdt import ABSENT, FACE_A, FACE_B, UNKNOWN
from ue_assess.tasks.scene import Region

STEP = fdt.READ_STEP_S
CELL = fdt.MAP_CELL_M
PITCH = 0.046
TOP, BLOCK, RADIUS = 0.058, 0.045, 0.011  # the demo board: peg tops, block surface, peg radius (m)


# ---------------------------------------------------------------------------------
# Finding the board
# ---------------------------------------------------------------------------------


def board_map(angle_deg=33.0, missing=(), clutter=()):
    """Height map of a block carrying a 4 x 4 grid of pegs, turned on the table.

    Returns the map and the peg centers (16, 2) in meters from the map's corner.
    ``clutter`` adds round things of a given height: (x, y, height).
    """
    cells = int(0.40 / CELL)
    ys, xs = (np.mgrid[0:cells, 0:cells] + 0.5) * CELL
    a = np.radians(angle_deg)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    center = np.array([0.20, 0.20])
    pegs = np.array([center + PITCH * ((i - 1.5) * u + (j - 1.5) * v) for j in range(4) for i in range(4)])
    offset = np.stack([xs - center[0], ys - center[1]], axis=-1)
    height = np.where((np.abs(offset @ u) < 2.3 * PITCH) & (np.abs(offset @ v) < 2.3 * PITCH), BLOCK, 0.0)
    for k, peg in enumerate(pegs):
        if k not in missing:
            height[np.hypot(xs - peg[0], ys - peg[1]) <= RADIUS] = TOP
    for x, y, h in clutter:
        height[np.hypot(xs - x, ys - y) <= 0.008] = h
    return height.astype(np.float32), pegs


def grid_of(height):
    cells, top, base = fdt.find_pegs(height, CELL)
    return fdt.fit_grid((cells + 0.5) * CELL, top, base)


def test_steady_height_is_the_lowest_level_that_keeps_recurring():
    arm = [0.11, 0.15, 0.19, 0.13, 0.17, 0.21, 0.12]
    maps = np.full((10, 1, 4), np.nan, dtype=np.float32)
    maps[:, 0, 0] = BLOCK  # always seen at one height
    maps[:, 0, 1] = [BLOCK] * 3 + arm  # under a moving arm most of the time
    maps[:, 0, 2] = [0.120] * 6 + [TOP] * 4  # an arm rests over a peg: both are steady, the peg is the lower
    maps[0, 0, 3] = BLOCK  # seen only once
    steady = fdt.steady_height(maps)[0]
    assert steady[:3] == pytest.approx([BLOCK, BLOCK, TOP], abs=1e-4)
    assert np.isnan(steady[3])


def test_finds_a_turned_board_among_clutter():
    # Things on the bare table, and a lump on the block that is on no grid place.
    height, pegs = board_map(clutter=[(0.05, 0.05, 0.020), (0.06, 0.33, 0.012), (0.20, 0.223, 0.056)])
    grid = grid_of(height)
    assert grid.standing.shape == (4, 4) and grid.standing.all()
    assert grid.pitch == pytest.approx(PITCH, abs=0.001)
    assert grid.top_m == pytest.approx(TOP, abs=0.002) and grid.block_m == pytest.approx(BLOCK, abs=0.002)
    nodes = grid.nodes()
    nearest = np.linalg.norm(nodes[:, None] - pegs[None], axis=2).min(axis=1)
    assert nearest.max() < 0.002
    # Rows run most nearly along x, whichever two pegs seeded the fit.
    assert (nodes[1] - nodes[0])[0] > abs((nodes[1] - nodes[0])[1])


def test_site_numbers_do_not_depend_on_how_the_board_is_turned_within_a_quarter_turn():
    for angle in (-30.0, 0.0, 20.0, 40.0):
        height, pegs = board_map(angle_deg=angle)
        nodes = grid_of(height).nodes()
        assert np.linalg.norm(nodes - pegs, axis=1).max() < 0.002, angle


def test_pegs_that_are_out_leave_their_places_on_the_grid():
    height, pegs = board_map(missing=(5, 15))
    grid = grid_of(height)
    assert grid.standing.shape == (4, 4)
    assert np.nonzero(~grid.standing.ravel())[0].tolist() == [5, 15]
    assert np.linalg.norm(grid.nodes() - pegs, axis=1).max() < 0.002


def test_no_board_no_grid():
    flat = np.zeros((200, 200), dtype=np.float32)
    assert grid_of(flat) is None
    # Round things standing on the bare table are not pegs in a block.
    for x, y in ((0.10, 0.10), (0.146, 0.10), (0.10, 0.146), (0.146, 0.146), (0.192, 0.10)):
        flat[np.hypot(*(np.mgrid[0:200, 0:200][::-1] * CELL - np.array([x, y])[:, None, None])) <= RADIUS] = 0.012
    assert grid_of(flat) is None
    # Three pegs are too few to show a grid.
    height, _ = board_map(missing=tuple(range(3, 16)))
    assert grid_of(height) is None


def test_solve_grid_is_exact_for_points_on_a_grid():
    origin, u = np.array([0.31, -0.07]), np.array([0.040, 0.021])
    steps = np.array([[0, 0], [3, 0], [1, 2], [2, 3], [0, 1]])
    points = origin + steps[:, :1] * u + steps[:, 1:] * np.array([-u[1], u[0]])
    found_origin, found_u = fdt.solve_grid(points, steps)
    assert found_origin == pytest.approx(origin) and found_u == pytest.approx(u)


MAP = Region(0.0, 0.0, 0.40, 0.40)  # the table area that ``board_map`` draws


def pushed_map(height, cells_x, cells_y):
    """The same height map with everything on it moved by whole cells."""
    return np.roll(height, (cells_y, cells_x), axis=(0, 1))


def test_a_board_pushed_during_the_recording_is_found_where_it_first_stood():
    height, pegs = board_map()
    later = pushed_map(height, 15, 5)  # 30 mm and 10 mm: more than half a peg spacing
    maps = np.stack([height] * 6 + [later] * 6)
    # Steadied over all looks, the two places blend and no board is left.
    blended = grid_of(fdt.steady_height(maps))
    assert blended is None or blended.standing.sum() < 16
    grid, steady, same = fdt.grid_in(maps, MAP)
    assert grid.standing.shape == (4, 4) and grid.standing.all()
    assert np.linalg.norm(grid.nodes() - pegs, axis=1).max() < 0.002
    assert same.tolist() == [True] * 6 + [False] * 6
    assert steady[100, 100] == pytest.approx(BLOCK, abs=1e-4)
    # With nothing moved, every look is used.
    assert fdt.grid_in(np.stack([height] * 5), MAP)[2].all()


def test_a_single_look_at_something_like_pegs_is_not_a_board():
    height, _ = board_map()
    flat = np.zeros_like(height)
    assert fdt.grid_in(np.stack([flat, flat, height, flat, flat]), MAP) is None
    assert fdt.grid_in(np.stack([flat] * 3), MAP) is None


def peg_cells(pegs):
    return MAP.cell_of(pegs, CELL)


def test_height_maps_say_where_pegs_stand_and_where_the_ground_is_bare():
    height, pegs = board_map(missing=(5,), clutter=[(0.05, 0.05, 0.012)])
    height[150:, 120:160] = 0.12  # an arm across one corner of the block
    height[20:30, 150:160] = np.nan  # a patch no camera saw
    says = fdt.peg_evidence(height, CELL, TOP, BLOCK)
    at = lambda xy: says[tuple(np.round(peg_cells(np.asarray(xy))).astype(int)[::-1])]  # noqa: E731
    assert at(pegs[0]) == 1.0  # a peg
    assert at(pegs[5]) == pytest.approx(-1.0, abs=0.01)  # its hole, empty
    assert at(0.5 * (pegs[0] + pegs[1])) == pytest.approx(-1.0, abs=0.01)  # the bare block between two pegs
    assert at([0.30, 0.06]) == -1.0  # the bare table
    assert at([0.05, 0.05]) == 0.0  # something narrow that is on the table, not on the block
    assert says[170, 140] == 0.0 and says[25, 155] == 0.0  # under the arm, and unseen
    assert says.min() >= -1.0 and says.max() <= 1.0


def test_a_board_shifted_by_one_row_shows_bare_places_and_pegs_outside_its_grid():
    height, pegs = board_map()
    says = fdt.peg_evidence(height, CELL, TOP, BLOCK)
    aim = int(round(fdt.PEG_AIM_M / CELL))
    places = pegs.reshape(4, 4, 2)
    outside = fdt.outside_places(places)
    assert fdt.pegs_seen(says, peg_cells(pegs), aim) == (16, 0)
    assert fdt.pegs_seen(says, peg_cells(outside), aim)[0] == 0
    # Taken for itself one row over: twelve pegs still fit, which is why it has to be asked.
    step = places[0, 1] - places[0, 0]
    assert fdt.pegs_seen(says, peg_cells(pegs + step), aim) == (12, 4)
    assert fdt.pegs_seen(says, peg_cells(outside + step), aim)[0] == 4
    # Spots off the map show nothing either way.
    assert fdt.pegs_seen(says, peg_cells(pegs + 5.0), aim) == (0, 0)


def test_the_spots_outside_a_grid_lie_one_spacing_beyond_it():
    _, pegs = board_map(angle_deg=20.0)
    outside = fdt.outside_places(pegs.reshape(4, 4, 2))
    assert len(outside) == 20
    nearest = np.linalg.norm(outside[:, None] - pegs[None], axis=2).min(axis=1)
    assert nearest.min() == pytest.approx(PITCH, abs=1e-6) and nearest.max() == pytest.approx(PITCH * np.sqrt(2.0), abs=1e-6)
    # A single row has no step across itself; the spacing along it serves both ways.
    for row in (fdt.outside_places(pegs[:4].reshape(1, 4, 2)), fdt.outside_places(pegs[:4].reshape(4, 1, 2))):
        nearest = np.linalg.norm(row[:, None] - pegs[None, :4], axis=2).min(axis=1)
        assert len(row) == 14
        assert nearest.min() == pytest.approx(PITCH, abs=1e-6) and nearest.max() == pytest.approx(PITCH * np.sqrt(2.0), abs=1e-6)


def test_the_push_between_two_findings_of_the_board_is_recovered():
    _, pegs = board_map()
    sites = np.column_stack([pegs, np.full(16, TOP)])
    place = np.array([0.062, -0.031, np.radians(7.0)])
    after = fdt.pushed(sites, place)[:, :2].reshape(4, 4, 2)
    assert fdt.place_between(pegs.reshape(4, 4, 2), after) == pytest.approx(place, abs=1e-9)
    # Found again with its rows and columns swapped, as a square
    # grid may be: still the same push, not a quarter turn more.
    assert fdt.place_between(pegs.reshape(4, 4, 2), np.rot90(after, 1)) == pytest.approx(place, abs=1e-9)
    assert fdt.place_between(pegs.reshape(4, 4, 2), np.rot90(after, 2)) == pytest.approx(place, abs=1e-9)


def test_the_blocks_outline_follows_its_top_not_the_readings_smeared_down_its_far_side():
    height, pegs = board_map(angle_deg=20.0)
    grid = grid_of(height)
    ys, xs = (np.mgrid[0:height.shape[0], 0:height.shape[1]] + 0.5) * CELL
    near = (np.hypot(xs[..., None] - pegs[:, 0], ys[..., None] - pegs[:, 1]) <= PITCH).any(axis=2)
    side = 4.6 * PITCH  # the block ``board_map`` draws
    outline = fdt._block_outline(height, MAP, grid, near)
    lengths = np.linalg.norm(np.roll(outline, -1, axis=0) - outline, axis=1)
    assert lengths == pytest.approx([side] * 4, abs=0.006) and outline.mean(axis=0) == pytest.approx([0.20, 0.20], abs=0.003)
    # Depth readings between the block's top and the table, 2 cm out along one side, do not widen it.
    u = np.array([np.cos(np.radians(20.0)), np.sin(np.radians(20.0))])
    offset = np.stack([xs - 0.20, ys - 0.20], axis=-1)
    smeared = height.copy()
    smeared[(offset @ u > 0.5 * side) & (offset @ u < 0.5 * side + 0.02) & (np.abs(offset @ [-u[1], u[0]]) < 0.5 * side)] = 0.6 * BLOCK
    again = fdt._block_outline(smeared, MAP, grid, near)
    assert np.linalg.norm(np.roll(again, -1, axis=0) - again, axis=1) == pytest.approx([side] * 4, abs=0.006)


def flat_view(shift_cells=(0.0, 0.0)):
    """A flattened color view (1 mm cells) of sixteen dark tops on a light board.

    Returns the image, the true centers of the tops as (column, row) cells, and each
    top's whole steps on the grid.
    """
    a = np.radians(33.0)
    u = PITCH / 0.001 * np.array([np.cos(a), np.sin(a)])
    steps = np.array([[i, j] for j in range(4) for i in range(4)])
    cells = np.array([130.0, 130.0]) + (steps[:, :1] - 1.5) * u + (steps[:, 1:] - 1.5) * np.array([-u[1], u[0]]) + shift_cells
    ys, xs = np.mgrid[0:260, 0:260]
    image = np.full((260, 260, 3), (150, 160, 170), dtype=np.uint8)
    for x, y in cells:
        image[np.hypot(xs - x, ys - y) <= RADIUS / 0.001] = (40, 35, 30)
    return image, cells, steps


def test_tops_are_found_in_a_view_that_is_off_by_a_few_millimeters():
    image, cells, steps = flat_view()
    contrast = fdt.top_contrast(image, 0.001, PITCH)
    guess = cells - np.array([3.0, -2.0])
    shift, found = fdt.best_shift([contrast], [guess], reach=8)
    assert shift.tolist() == [3.0, -2.0] and found > 50.0
    # A quarter of the tops may be hidden without moving the answer.
    hidden = image.copy()
    for x, y in cells[:4]:
        hidden[int(y) - 14:int(y) + 14, int(x) - 14:int(x) + 14] = (150, 160, 170)
    assert fdt.best_shift([fdt.top_contrast(hidden, 0.001, PITCH)], [guess], reach=8)[0].tolist() == [3.0, -2.0]
    # Each top is then found on its own and a grid put through them.
    fitted = fdt.grid_in_view(contrast, guess + np.array([1.0, 1.0]), steps, reach=8)
    assert np.abs(fitted - cells).max() < 1.0


def test_top_radius_is_measured_at_the_rim():
    image, cells, _ = flat_view()
    assert fdt.top_radius(image, cells, 0.001, PITCH) == pytest.approx(RADIUS, abs=0.001)
    # A view without tops has no rim to measure.
    assert fdt.top_radius(np.full_like(image, 128), cells, 0.001, PITCH) is None


# ---------------------------------------------------------------------------------
# Reading the pegs
# ---------------------------------------------------------------------------------

DARK, LIGHT = np.array([40.0, 35.0, 30.0]), np.array([205.0, 190.0, 170.0])
WOOD, SKIN = np.array([150.0, 160.0, 170.0]), np.array([80.0, 100.0, 150.0])
SIDE = 0.052  # height the depth sensor reports on the side of a standing peg

# What a camera sees at a peg place in each situation: color of the patch on the
# top, its unevenness, and the heights seen on the top and on the side.
SEEN = {
    "A": (DARK, 3.0, TOP, SIDE),
    "B": (LIGHT, 4.0, TOP, SIDE),
    "B in shadow": (0.65 * LIGHT, 3.0, TOP, SIDE),
    "hand over it": (SKIN, 6.0, 0.090, 0.070),
    "fingertip on the top": (SKIN, 4.0, 0.062, SIDE),
    "gone": (WOOD, 5.0, BLOCK, 0.040),
    "held half way in": (WOOD, 4.0, 0.066, 0.060),  # the patch on the top sees the peg's side
    "resting crooked": (LIGHT, 5.0, 0.065, 0.061),
    "rim of the top": (0.5 * (LIGHT + WOOD), 40.0, TOP, SIDE),
    "no depth": (DARK, 3.0, np.nan, np.nan),
    # A black face can be read far below the light one, or not at all, while the
    # side of the peg reads as it always does.
    "A read low": (DARK, 3.0, TOP - 0.012, SIDE),
    "A read lower": (DARK, 3.0, TOP - 0.022, SIDE),
    "A read a little low": (DARK, 3.0, TOP - 0.004, SIDE),
    "A without depth on the top": (DARK, 3.0, np.nan, SIDE),
    # A fingertip as dark as that face over a peg turned light side up, read where
    # the light top reads.
    "dark fingertip over B": (DARK, 3.0, TOP - 0.002, SIDE),
    "finger lying on the top": (SKIN, 4.0, 0.070, SIDE),
    # The side patch sees into the empty hole, the top patch the fingers above it.
    "fingers over the empty hole": (SKIN, 6.0, 0.075, 0.040),
}


def looks_of(*sites, seed=0):
    """Looks of one camera at some peg places; each place a list of (situation, looks)."""
    rng = np.random.default_rng(seed)
    instants = sum(n for _, n in sites[0])
    looks = fdt.Looks.blank(instants, len(sites))
    for s, script in enumerate(sites):
        k = 0
        for situation, n in script:
            color, spread, top, side = SEEN[situation]
            looks.color[k:k + n, s] = color + rng.normal(0.0, 2.0, (n, 3))
            looks.spread[k:k + n, s] = spread
            looks.top[k:k + n, s] = top + rng.normal(0.0, 0.0005, n)
            looks.side[k:k + n, s] = side + rng.normal(0.0, 0.0005, n)
            k += n
        assert k == instants
    return looks


def named(looks, script):
    """The names given to one place's looks, one per situation of its script (must be unanimous)."""
    faces = fdt.learn_faces(looks, np.ones(looks.spread.shape[1], dtype=bool))
    state = fdt.name_looks(looks, faces)
    out, k = [], 0
    for _, n in script:
        assert len(set(state[k:k + n, 0].tolist())) == 1
        out.append(int(state[k, 0]))
        k += n
    return out


def test_two_faces_are_learned_whichever_way_round_they_start():
    rng = np.random.default_rng(1)
    looks = np.vstack([rng.normal(LIGHT, 4.0, (150, 3)), rng.normal(DARK, 3.0, (200, 3)), rng.uniform(0, 255, (30, 3))])
    faces, scatter = fdt.find_faces(looks)
    assert len(faces) == 2 and scatter < 8.0
    assert faces[0] == pytest.approx(DARK, abs=3.0) and faces[1] == pytest.approx(LIGHT, abs=3.0)
    one, _ = fdt.find_faces(np.vstack([rng.normal(DARK, 3.0, (200, 3)), rng.uniform(0, 255, (20, 3))]))
    assert len(one) == 1 and one[0] == pytest.approx(DARK, abs=3.0)


def test_shadow_darkens_a_face_but_nothing_brightens_one():
    apart = float(np.linalg.norm(LIGHT - DARK))
    assert fdt.shaded_distance(0.7 * LIGHT, LIGHT) < 1.0
    assert fdt.shaded_distance(1.3 * LIGHT, LIGHT) == pytest.approx(0.3 * np.linalg.norm(LIGHT))
    # Darker than the deepest shadow allowed, so it is not explained as that face.
    assert fdt.shaded_distance(0.3 * LIGHT, LIGHT) > fdt.FACE_MATCH * apart
    assert fdt.shaded_distance(DARK, LIGHT) > fdt.FACE_MATCH * apart and fdt.shaded_distance(LIGHT, DARK) > fdt.FACE_MATCH * apart


def test_each_look_is_named_only_when_depth_and_color_agree():
    script = [("A", 60), ("hand over it", 10), ("gone", 15), ("held half way in", 10), ("resting crooked", 10), ("B in shadow", 20),
              ("fingertip on the top", 8), ("rim of the top", 6), ("B", 60), ("no depth", 6)]
    untouched = [("A", 205)]
    names = named(looks_of(script, untouched), script)
    assert names == [FACE_A, UNKNOWN, ABSENT, UNKNOWN, UNKNOWN, FACE_B, UNKNOWN, UNKNOWN, FACE_B, UNKNOWN]


def test_a_board_that_starts_light_side_up_reads_the_same():
    script = [("B", 60), ("hand over it", 10), ("gone", 15), ("A", 60)]
    assert named(looks_of(script, [("B", 145)]), script) == [FACE_B, UNKNOWN, ABSENT, FACE_A]


def test_a_face_seen_only_in_shadow_is_still_read_at_its_place():
    # The peg is turned just before the recording ends and the hand's shadow stays on
    # it; the other peg shows what the face looks like in the light.
    script = [("A", 100), ("gone", 15), ("B in shadow", 30)]
    assert named(looks_of(script, [("A", 60), ("B", 85)]), script) == [FACE_A, ABSENT, FACE_B]


def test_a_face_whose_top_the_depth_sensor_reads_low_is_still_learned_and_read():
    # Light side up for most of the recording, so that most top readings are the
    # light face's. An empty hole reads on the top where the black face does; only
    # the side distinguishes them.
    script = [("A read low", 30), ("A without depth on the top", 10), ("A read lower", 20), ("gone", 15), ("dark fingertip over B", 6),
              ("B", 150), ("hand over it", 10), ("resting crooked", 10)]
    looks = looks_of(script, [("A read low", 60), ("B", 191)])
    assert fdt.learn_faces(looks, np.ones(2, dtype=bool)).color.shape[1] == 2
    assert named(looks, script) == [FACE_A, FACE_A, FACE_A, ABSENT, UNKNOWN, FACE_B, UNKNOWN, UNKNOWN]


def test_a_dark_face_read_higher_than_usual_is_read_until_it_reaches_where_the_light_face_reads():
    # The black top reads 22 mm low most of the time, and 12 mm low for a while before
    # the peg is handled; a dark fingertip over the turned peg reads at the light top.
    script = [("A read lower", 100), ("A read low", 15), ("gone", 10), ("fingers over the empty hole", 6), ("gone", 5), ("B", 140),
              ("dark fingertip over B", 6), ("B", 10)]
    looks = looks_of(script, [("A read lower", 100), ("B", 192)])
    assert named(looks, script) == [FACE_A, FACE_A, ABSENT, UNKNOWN, ABSENT, FACE_B, UNKNOWN, FACE_B]


def test_a_face_whose_top_keeps_returning_to_two_heights_is_read_at_both():
    # Both heights lie within twice LEVEL_M of the light top, where the dark face is
    # held to the heights it keeps being read at.
    script = [("A read low", 80), ("A read a little low", 40), ("gone", 15), ("B", 100)]
    looks = looks_of(script, [("A read low", 80), ("B", 155)])
    assert named(looks, script) == [FACE_A, FACE_A, ABSENT, FACE_B]


def test_a_finger_lying_on_a_top_is_not_learned_as_a_second_face():
    # Only the light face shows, and a finger rests on the top for a while with the
    # side of the peg in view (for less than a fifth of the recording, which would
    # make its height one that keeps recurring).
    script = [("B", 150), ("finger lying on the top", 40), ("B", 50)]
    looks = looks_of(script)
    assert fdt.learn_faces(looks, np.ones(1, dtype=bool)).color.shape[1] == 1
    assert named(looks, script) == [FACE_A, UNKNOWN, FACE_A]


def test_the_top_of_a_standing_peg_is_bounded_by_the_highest_height_it_keeps_being_read_at():
    standing = np.ones((100, 1), dtype=bool)
    rng = np.random.default_rng(3)
    # A dark face read anywhere up to 3 cm low, the light face, and a hand over the peg.
    top = np.concatenate([TOP - 0.03 * rng.random(40), TOP + rng.normal(0.0, 0.0005, 50), 0.07 + 0.03 * rng.random(10)])[:, None]
    assert fdt.top_ceiling(top, standing)[0] == pytest.approx(TOP, abs=0.002)
    assert np.isnan(fdt.top_ceiling(top, np.zeros_like(standing))[0])
    assert np.isnan(fdt.highest_usual(np.array([np.nan, np.nan])))


def test_a_camera_that_never_gets_a_clean_look_learns_nothing():
    script = [("hand over it", 40)]
    looks = looks_of(script)
    looks.spread[:] = np.nan
    assert fdt.learn_faces(looks, np.ones(1, dtype=bool)) is None


def test_patches_lie_on_the_peg():
    tops = np.array([[0.0, 0.0, TOP], [PITCH, 0.0, TOP]])
    on_top = fdt.top_patch(tops, 0.005)
    assert on_top.shape[1] > 30 and np.all(on_top[..., 2] == TOP)
    assert np.linalg.norm(on_top[..., :2] - tops[:, None, :2], axis=2).max() <= 0.005 + 1e-9
    on_side = fdt.side_patch(tops, BLOCK, RADIUS, np.array([1.0, 0.0, 0.45]))
    assert np.linalg.norm(on_side[..., :2] - tops[:, None, :2], axis=2) == pytest.approx(RADIUS)
    # On the half that faces the camera (which is at +x), between mouth and rim.
    assert (on_side[0, :, 0] >= RADIUS * np.cos(np.radians(fdt.SIDE_ARC_DEG)) - 1e-9).all()
    assert on_side[..., 2].min() > BLOCK + 0.002 and on_side[..., 2].max() < TOP - 0.002


def test_a_camera_right_above_a_peg_or_looking_down_at_it_steeply_reads_no_side_of_it():
    tops = np.array([[0.0, 0.0, TOP], [PITCH, 0.0, TOP], [3 * PITCH, 0.0, TOP]])
    # Straight above the first peg, 40 cm above the table: steeper than SIDE_STEEPEST_DEG over the second peg too, but not the third.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        on_side = fdt.side_patch(tops, BLOCK, RADIUS, np.array([0.0, 0.0, 0.40]))
    elevation = np.degrees(np.arctan2(0.40 - TOP, [0.0, PITCH, 3 * PITCH]))
    assert elevation[1] > fdt.SIDE_STEEPEST_DEG > elevation[2]
    assert np.isnan(on_side[:2]).all() and np.isfinite(on_side[2]).all()
    # A camera looking down at 45 degrees reads the side of every peg.
    assert np.isfinite(fdt.side_patch(tops, BLOCK, RADIUS, np.array([-0.40, 0.0, 0.40 + TOP]))).all()


def test_cameras_are_made_to_use_the_same_names():
    a = np.array([[FACE_A, FACE_A, UNKNOWN, ABSENT, FACE_B, FACE_B]], dtype=np.int8).T
    swapped = np.array([[FACE_B, FACE_B, FACE_B, ABSENT, UNKNOWN, FACE_A]], dtype=np.int8).T
    first, second = fdt.same_faces([a, swapped])
    assert first.ravel().tolist() == a.ravel().tolist()
    assert second.ravel().tolist() == [FACE_A, FACE_A, FACE_A, ABSENT, UNKNOWN, FACE_B]
    assert fdt.same_faces([a, a.copy()])[1].ravel().tolist() == a.ravel().tolist()


def test_cameras_combine_to_what_they_agree_on():
    front = np.array([[FACE_A, FACE_A, UNKNOWN, UNKNOWN, ABSENT, FACE_B]], dtype=np.int8)
    side = np.array([[FACE_A, UNKNOWN, FACE_B, UNKNOWN, FACE_A, FACE_B]], dtype=np.int8)
    assert fdt.combine(np.stack([front, side])).ravel().tolist() == [FACE_A, FACE_A, FACE_B, UNKNOWN, UNKNOWN, FACE_B]
    assert fdt.combine(front[None]).ravel().tolist() == front.ravel().tolist()


def test_a_state_has_to_hold_to_count():
    time = np.arange(12) * STEP
    state = np.array([FACE_A] * 5 + [FACE_B] * 2 + [FACE_A] * 5, dtype=np.int8)[:, None]
    assert fdt.keep_held(time, state).ravel().tolist() == [FACE_A] * 5 + [UNKNOWN] * 2 + [FACE_A] * 5
    # Four looks in a row span a tenth of a second and stay.
    state = np.array([UNKNOWN] * 4 + [ABSENT] * 4 + [UNKNOWN] * 4, dtype=np.int8)[:, None]
    assert fdt.keep_held(time, state).ravel().tolist() == state.ravel().tolist()


def test_run_lengths_cover_the_whole_timeline():
    time = np.arange(6) * 0.5
    runs = fdt.run_lengths(time, np.array([1, 1, 0, 0, 0, 2]), 0.5, fdt.STATE_NAMES)
    assert runs == [[0.0, 1.0, "face A up"], [1.0, 2.5, "cannot tell"], [2.5, 3.0, "face B up"]]
    assert fdt.run_lengths(time[:0], np.array([]), 0.5, fdt.STATE_NAMES) == []


def timeline(duration):
    return np.arange(0.0, duration, STEP)


def states(time, *steps):
    """One peg's readings: ``steps`` are (from_s, state), each lasting until the next."""
    out = np.full(len(time), UNKNOWN, dtype=np.int8)
    for start, state in steps:
        out[time >= start - 1e-9] = state
    return out


def test_lift_and_turn_with_the_spans_the_readings_allow():
    time = timeline(10.0)
    state = states(time, (0.0, FACE_A), (2.0, UNKNOWN), (2.3, ABSENT), (3.0, UNKNOWN), (3.4, FACE_B))
    lift, turn = fdt.site_events(time, state, site=7)
    assert (lift.kind, turn.kind, lift.site) == ("lift", "turn", 7)
    assert lift.earliest == pytest.approx(2.0 - STEP, abs=1e-6) and lift.latest == pytest.approx(2.3, abs=STEP)
    assert lift.time == pytest.approx(0.5 * (lift.earliest + lift.latest))
    assert turn.earliest == pytest.approx(3.0 - STEP, abs=STEP) and turn.latest == pytest.approx(3.4, abs=STEP)
    # A return is stamped when the peg is first seen back in its hole.
    assert turn.time == turn.latest
    assert (turn.evidence["seen_from_s"], turn.evidence["seen_until_s"]) == pytest.approx((3.4, time[-1]), abs=STEP)
    assert (turn.evidence["before"], turn.evidence["after"]) == ("peg absent", "face B up")


def test_a_peg_put_back_unturned_is_a_replace():
    time = timeline(10.0)
    state = states(time, (0.0, FACE_A), (2.0, ABSENT), (3.0, FACE_A), (5.0, ABSENT), (6.0, FACE_B))
    assert [e.kind for e in fdt.site_events(time, state, 0)] == ["lift", "replace", "lift", "turn"]


def test_a_turn_hidden_by_the_hand_gives_an_inferred_lift_and_a_turn_sharing_the_span():
    time = timeline(10.0)
    state = states(time, (0.0, FACE_A), (2.0, UNKNOWN), (3.5, FACE_B))
    lift, turn = fdt.site_events(time, state, 0)
    assert lift.confidence == INFERRED and (lift.earliest, lift.latest) == (turn.earliest, turn.latest)
    assert lift.earliest < lift.time < turn.time == turn.latest
    assert lift.flags and turn.flags


def test_nothing_is_made_of_a_peg_whose_start_was_not_seen():
    time = timeline(10.0)
    # Out of its hole when first seen: it cannot be said whether it comes back turned.
    assert fdt.site_events(time, states(time, (0.0, ABSENT), (3.0, FACE_B)), 0) == []
    # Never readable, or never changing: no events either.
    assert fdt.site_events(time, states(time), 0) == []
    assert fdt.site_events(time, states(time, (0.0, FACE_A)), 0) == []


def test_a_site_first_read_after_the_board_began_to_change_is_read_late():
    time = timeline(10.0)
    state = np.stack([states(time, (0.0, FACE_A), (2.0, ABSENT), (3.0, FACE_B)),  # the board changes from 2 s on
                      states(time, (0.5, FACE_A)),  # first read before that
                      states(time, (4.0, ABSENT), (5.0, FACE_B)),  # first read after it
                      states(time)], axis=1)  # never read
    assert fdt.read_late(time, state) == [2]
    # While nothing has changed anywhere, a first reading is what the peg showed from the start.
    assert fdt.read_late(time, state[:, 1:]) == []


def test_a_peg_read_late_is_taken_to_have_begun_like_the_others_and_its_events_say_so():
    time = timeline(10.0)
    # Unreadable until its hole is seen empty at 4 s; back with the other face at 5 s.
    lift, turn = fdt.site_events(time, states(time, (4.0, ABSENT), (4.5, UNKNOWN), (5.0, FACE_B)), 0, began=FACE_A)
    assert (lift.kind, turn.kind) == ("lift", "turn") and fdt.UNSEEN_BEFORE in lift.flags and fdt.UNSEEN_BEFORE in turn.flags
    # The lift can have been at any time before the hole was seen empty, and is stamped there.
    assert lift.earliest == time[0] and lift.time == lift.latest == pytest.approx(4.0, abs=STEP)
    assert lift.evidence["before"] == "not seen" and turn.earliest == pytest.approx(4.5 - STEP, abs=STEP)
    # First read when it is already back: lifted and turned at some time before that, both stamped at that first sight.
    lift, turn = fdt.site_events(time, states(time, (5.0, FACE_B)), 0, began=FACE_A)
    assert (lift.kind, lift.confidence, turn.kind) == ("lift", INFERRED, "turn")
    assert (turn.earliest, turn.latest) == pytest.approx((0.0, 5.0), abs=STEP) and lift.time == turn.time == turn.latest
    assert lift.flags == turn.flags == [fdt.UNSEEN_BEFORE]
    # Back with the face it is taken to have had: put back unturned. What it does later is seen and needs no assumption.
    events = fdt.site_events(time, states(time, (4.0, ABSENT), (5.0, FACE_A), (6.0, ABSENT), (7.0, FACE_B)), 0, began=FACE_A)
    assert [e.kind for e in events] == ["lift", "replace", "lift", "turn"]
    assert [fdt.UNSEEN_BEFORE in e.flags for e in events] == [True, True, False, False]
    # A peg first read with that face up needs no assumption at all.
    events = fdt.site_events(time, states(time, (3.0, FACE_A), (4.0, ABSENT), (5.0, FACE_B)), 0, began=FACE_A)
    assert [e.kind for e in events] == ["lift", "turn"] and not any(e.flags for e in events)


# ---------------------------------------------------------------------------------
# The board being pushed
# ---------------------------------------------------------------------------------


def test_a_board_that_stays_put_is_one_stretch_exactly_where_it_was_found():
    rng = np.random.default_rng(2)
    places = np.column_stack([rng.normal(0, 0.001, (40, 2)), np.radians(rng.integers(0, 2, 40))])
    places[17] = (0.020, -0.015, 0.1)  # one odd answer, as from an arm across the board
    doubted = np.zeros(40, dtype=bool)
    doubted[[5, 30]] = True  # and two moments of doubt, each over by the next check
    (first, last, place, in_doubt), = fdt.board_stretches(places, doubted)
    assert (first, last, in_doubt) == (0, 40, False) and place.tolist() == [0.0, 0.0, 0.0]


def test_a_push_splits_the_recording_where_it_happened():
    places = np.zeros((30, 3))
    places[12:] = (0.015, 0.006, np.radians(4.0))
    before, after = fdt.board_stretches(places, np.zeros(30, dtype=bool))
    assert before[:2] == (0, 12) and after[:2] == (12, 30)
    assert before[2].tolist() == [0.0, 0.0, 0.0] and after[2] == pytest.approx([0.015, 0.006, np.radians(4.0)])
    assert not before[3] and not after[3]


def test_doubt_that_lasts_splits_the_recording_even_where_the_place_looks_the_same():
    # A board pushed by exactly one row is found "where it was"; only the doubt shows it.
    doubted = np.zeros(30, dtype=bool)
    doubted[12:] = True
    before, after = fdt.board_stretches(np.zeros((30, 3)), doubted)
    assert (before[0], before[1], before[3]) == (0, 12, False) and (after[0], after[1], after[3]) == (12, 30, True)


def test_one_odd_stretch_of_checks_does_not_leave_the_board_in_two_pieces():
    rng = np.random.default_rng(4)
    places = np.column_stack([rng.normal(0.060, 0.0005, (40, 2)), np.zeros(40)])
    places[20:23, 2] = np.radians([1.9, 2.1, 1.9])  # for three checks the turn comes out near the limit
    stretches = fdt.board_stretches(places, np.zeros(40, dtype=bool))
    assert [(first, last) for first, last, _, _ in stretches] == [(0, 40)]
    assert stretches[0][2][:2] == pytest.approx([0.060, 0.060], abs=0.001)


def course(n_checks, searches, afresh):
    """``board_course`` with the search and the fresh look scripted.

    ``searches`` maps (begin, where the search starts from, in mm) to the stretches it
    finds, and ``afresh`` maps (first, last) to the place the depth data show there.
    Returns the course with places in mm and the stretches that were looked at afresh.
    """
    asked = []

    def follow(begin, near):
        return [(a, b, np.array([*place, 0.0]) / 1000.0, doubt) for a, b, place, doubt in searches[(begin, tuple(np.round(near[:2] * 1000.0)))]]

    def look_afresh(first, last):
        asked.append((first, last))
        return None if afresh[(first, last)] is None else np.array([*afresh[(first, last)], 0.0]) / 1000.0

    found = fdt.board_course(n_checks, follow, look_afresh, lambda place, other: np.hypot(*(place[:2] - other[:2])) < 0.5 * PITCH)
    return [(first, last, tuple(np.round(place[:2] * 1000.0))) for first, last, place in found], asked


def test_a_board_that_is_found_where_it_was_needs_no_second_look():
    assert course(30, {(0, (0, 0)): [(0, 30, (0, 0), False)]}, {}) == ([(0, 30, (0, 0))], [])


def test_a_push_that_the_search_follows_is_checked_against_the_depth_data_and_kept_as_the_search_has_it():
    searches = {(0, (0, 0)): [(0, 12, (0, 0), False), (12, 30, (15, 4), False)]}
    # The depth data put the board 9 mm from where the search has it: the same rows, less finely placed.
    assert course(30, searches, {(12, 30): (9, 11)}) == ([(0, 12, (0, 0)), (12, 30, (15, 4))], [(12, 30)])
    # They show no board at all: what the search says is not taken on trust.
    assert course(30, searches, {(12, 30): None})[0] == [(0, 12, (0, 0))]


def test_a_board_pushed_far_is_followed_from_where_the_depth_data_show_it():
    # After the push the search finds the rows one off, mostly in doubt, for a while not.
    searches = {(0, (0, 0)): [(0, 6, (0, 0), False), (6, 20, (12, -22), True), (20, 24, (13, -23), False), (24, 30, (12, -22), True)],
                (6, (79, -30)): [(0, 24, (80, -31), False)]}
    found, asked = course(30, searches, {(6, 20): (79, -30)})
    assert found == [(0, 6, (0, 0)), (6, 30, (80, -31))]
    # The stretch that the search did not doubt is never read one row off, and one fresh look was enough.
    assert asked == [(6, 20)]
    # Where the search still has it on other rows than the depth data, although it started from them, it is read where they show it.
    searches[(6, (79, -30))] = [(0, 24, (51, -57), True)]
    assert course(30, searches, {(6, 20): (79, -30)})[0] == [(0, 6, (0, 0)), (6, 30, (79, -30))]


def test_a_board_pushed_beyond_the_reach_of_the_search_is_not_read_at_the_edge_of_that_reach():
    # Pushed 47 mm: the search, which reaches 30 mm, answers with its edge and doubts it; the depth data show the board
    # on the rows next to it. They are on the search's rows, yet the search has to start again from there to get it right.
    searches = {(0, (0, 0)): [(0, 12, (0, 0), False), (12, 30, (-28, 30), True)], (12, (-31, 33)): [(0, 18, (-29, 37), False)]}
    assert course(30, searches, {(12, 30): (-31, 33)})[0] == [(0, 12, (0, 0)), (12, 30, (-29, 37))]


def test_a_row_taken_for_its_neighbor_without_doubt_is_not_read():
    # Straight after a far push the search is sure of itself, one row off; the depth data of so short a stretch show no board.
    searches = {(0, (0, 0)): [(0, 12, (0, 0), False), (12, 15, (13, -23), False), (15, 30, (12, -22), True)],
                (15, (79, -30)): [(0, 15, (79, -30), False)]}
    found, _ = course(30, searches, {(12, 15): None, (15, 30): (79, -30)})
    assert found == [(0, 12, (0, 0)), (15, 30, (79, -30))]
    # Had they shown it where it really is, it would have been followed from there at once.
    searches[(12, (79, -30))] = [(0, 18, (79, -30), False)]
    assert course(30, searches, {(12, 15): (79, -30)})[0] == [(0, 12, (0, 0)), (12, 30, (79, -30))]


def test_a_search_thrown_off_while_the_board_stays_put_changes_nothing():
    # An arm across the board: doubt for a while, then an answer on other rows, and the board where it was throughout.
    searches = {(0, (0, 0)): [(0, 10, (0, 0), False), (10, 14, (0, 0), True), (14, 18, (29, -25), False), (18, 30, (0, 0), False)]}
    found, asked = course(30, searches, {(10, 14): (1, 1), (14, 18): (0, -1)})
    assert found == [(0, 30, (0, 0))] and asked == [(10, 14), (14, 18)]
    # Where the depth data show no board either, that stretch is left unread and the rest is read as before.
    assert course(30, searches, {(10, 14): None, (14, 18): (0, -1)})[0] == [(0, 10, (0, 0)), (14, 30, (0, 0))]


def test_a_board_found_a_little_off_for_a_moment_and_then_exactly_where_it_was_had_not_left():
    # A hand over the board: for two checks the search comes out 7 mm off, and the depth data of those checks show no board.
    searches = {(0, (0, 0)): [(0, 10, (0, 0), False), (10, 12, (6, -3), False), (12, 30, (0, 0), False)]}
    assert course(30, searches, {(10, 12): None}) == ([(0, 30, (0, 0))], [(10, 12)])
    # Not so if the search was in doubt then, or if the board is not found back where it was: that stretch stays unread.
    searches[(0, (0, 0))][1] = (10, 12, (6, -3), True)
    assert course(30, searches, {(10, 12): None})[0] == [(0, 10, (0, 0)), (12, 30, (0, 0))]
    searches = {(0, (0, 0)): [(0, 10, (0, 0), False), (10, 12, (6, -3), False), (12, 30, (12, -6), False)]}
    assert course(30, searches, {(10, 12): None, (12, 30): (12, -6)})[0] == [(0, 10, (0, 0)), (12, 30, (12, -6))]


def test_a_board_pushed_away_and_back_is_followed_both_ways():
    searches = {(0, (0, 0)): [(0, 10, (0, 0), False), (10, 20, (12, -22), True), (20, 30, (0, 0), False)],
                (10, (60, 20)): [(0, 10, (59, 19), False), (10, 20, (47, -8), True)],
                (20, (0, 0)): [(0, 10, (0, 0), False)]}
    found, _ = course(30, searches, {(10, 20): (60, 20), (20, 30): (0, 0)})
    assert found == [(0, 10, (0, 0)), (10, 20, (59, 19)), (20, 30, (0, 0))]


def test_pushed_moves_and_turns_the_sites_about_their_middle():
    sites = np.array([[0.0, 0.0, TOP], [PITCH, 0.0, TOP], [0.0, PITCH, TOP], [PITCH, PITCH, TOP]])
    moved = fdt.pushed(sites, np.array([0.010, -0.020, np.pi / 2]))
    assert moved[:, 2].tolist() == [TOP] * 4
    assert moved.mean(axis=0)[:2] == pytest.approx(sites.mean(axis=0)[:2] + [0.010, -0.020])
    # A quarter turn counterclockwise takes the first corner to where the second was.
    assert moved[0, :2] == pytest.approx(sites[1, :2] + [0.010, -0.020])


# ---------------------------------------------------------------------------------
# The hand
# ---------------------------------------------------------------------------------

# Offsets of the 21 joints from the point between the gripping fingertips, for a
# right hand reaching in from +x with its palm down. Fingertips of thumb, index and
# middle finger sit on the peg; ring and little finger are held away from it.
JOINTS = np.tile([0.015, 0.0, 0.02], (21, 1))
JOINTS[[4, 8, 12, 16, 20]] = [[0.012, 0.0, -0.005], [-0.012, 0.0, -0.005], [0.0, 0.012, -0.005], [0.020, 0.030, 0.010], [0.030, 0.040, 0.020]]
JOINTS[[0, 5, 9, 13, 17]] = [[0.090, 0.0, 0.060], [0.030, -0.020, 0.040], [0.030, -0.007, 0.045], [0.030, 0.007, 0.045], [0.030, 0.020, 0.040]]
REST = np.array([0.80, -0.20, 0.10])
# The span of that hand, as the tracker measures it: the largest distance between two of its palm joints.
SPAN = float(np.linalg.norm(JOINTS[[0, 5, 9, 13, 17], None] - JOINTS[None, [0, 5, 9, 13, 17]], axis=-1).max())


def hand(time, path, side="right", palm_up=False, seen_from=None, span=SPAN):
    """A hand of the given span whose gripping fingertips follow ``path``: (instant, point) pairs joined by straight moves.

    Two cameras see it throughout, and measure its span where they see it.
    """
    at, points = np.array([p[0] for p in path]), np.array([p[1] for p in path], dtype=float)
    grip = np.stack([np.interp(time, at, points[:, k]) for k in range(3)], axis=1)
    joints = (JOINTS * [1.0, -1.0, 1.0] if palm_up else JOINTS) * span / SPAN
    xyz = grip[:, None, :] + joints[None]
    state = np.full((len(time), 21), TWO_VIEWS, dtype=np.uint8)
    if seen_from is not None:
        xyz[time < seen_from], state[time < seen_from] = np.nan, MISSING
    return Hand3D(side=side, side_evidence={}, xyz=xyz, error_mm=np.full((len(time), 21), 3.0), state=state, occluded=np.zeros((len(time), 21), bool),
                  size_m=span, size_samples=int((state != MISSING).all(axis=1).sum()))


def test_palm_up_tells_a_turned_hand_from_one_held_flat():
    time = np.zeros(1)
    flat, turned = hand(time, [(0.0, REST)]), hand(time, [(0.0, REST)], palm_up=True)
    assert fdt.palm_up(flat.xyz, "right")[0] < -0.9 and fdt.palm_up(turned.xyz, "right")[0] > 0.9
    # The same joints belong to a left hand seen from the other side.
    assert fdt.palm_up(flat.xyz, "left")[0] > 0.9


def test_a_lift_begins_when_the_gripping_fingers_start_to_rise():
    time = np.arange(0.0, 4.0, 1.0 / 60.0)
    peg = np.array([0.40, 0.10, TOP])
    up = peg + [0.0, 0.0, 0.05]
    track = hand(time, [(0.0, REST), (1.0, peg), (1.6, peg), (1.8, up), (4.0, up)])
    tips = track.xyz[:, [4, 8, 12, 16, 20]]
    assert fdt.lift_instant(time, tips, peg, RADIUS + fdt.FINGER_M, 0.9, 2.0) == pytest.approx(1.6, abs=0.03)
    # Fingers working at this peg are not on the next one.
    assert fdt.lift_instant(time, tips, peg + [PITCH, 0.0, 0.0], RADIUS + fdt.FINGER_M, 1.1, 2.0) is None
    assert fdt.lift_instant(time, np.full_like(tips, np.nan), peg, RADIUS + fdt.FINGER_M, 0.9, 2.0) is None


def test_a_lift_hidden_together_with_the_return_is_looked_for_before_the_peg_was_out():
    time = np.arange(0.0, 6.0, 1.0 / 60.0)
    peg = np.array([0.40, 0.10, TOP])
    up, deeper = peg + [0.0, 0.0, 0.05], peg - [0.0, 0.0, 0.01]
    tips_of = lambda track: track.xyz[:, [4, 8, 12, 16, 20]]  # noqa: E731
    reach = RADIUS + fdt.FINGER_M
    # Gripped until 1.6 s, out of its hole until 3.0 s, seated and let go at 3.4 s.
    tips = tips_of(hand(time, [(0.0, REST), (1.0, peg), (1.6, peg), (1.8, up), (2.8, up), (3.0, peg), (3.4, peg), (3.6, REST), (6.0, REST)]))
    # Read as a span that ends with the lift, the fingers' last low instant is the seating of the peg.
    assert fdt.lift_instant(time, tips, peg, reach, 0.9, 3.5) == pytest.approx(3.4, abs=0.03)
    assert fdt.lift_instant(time, tips, peg, reach, 0.9, 3.5, back_too=True) == pytest.approx(1.6, abs=0.03)
    # Fingertips lost from sight for a moment while they grip are not the peg being out.
    lost = tips.copy()
    lost[(time > 1.2) & (time < 1.27)] = np.nan
    assert fdt.lift_instant(time, lost, peg, reach, 0.9, 1.5, back_too=True) == pytest.approx(1.5, abs=0.03)
    assert fdt.lift_instant(time, lost, peg, reach, 0.9, 3.5, back_too=True) == pytest.approx(1.6, abs=0.03)
    # Fingers that got lower pressing the peg home than they had been gripping it were that low only once. They cannot
    # say when the peg left: the answer stays their last low instant, within the span the board allows.
    tips = tips_of(hand(time, [(0.0, REST), (1.0, peg), (1.6, peg), (1.8, up), (2.8, up), (3.0, deeper), (3.4, deeper), (3.6, REST), (6.0, REST)]))
    assert fdt.lift_instant(time, tips, peg, reach, 0.9, 3.5, back_too=True) == pytest.approx(3.4, abs=0.03)


PEG = np.array([0.40, 0.10, TOP])  # the first peg of the reach tests
def test_a_peg_hidden_through_its_turn_was_in_the_hand_midway_through_the_fingers_time_at_it():
    time = np.arange(0.0, 12.0, 1.0 / 60.0)
    peg = np.array([0.40, 0.10, TOP])
    up, reach = peg + [0.0, 0.0, 0.05], RADIUS + fdt.FINGER_M
    tips_of = lambda track: track.xyz[:, [4, 8, 12, 16, 20]].copy()  # noqa: E731
    # Gripped from 1.0 s, out of its hole from 1.6 s to 3.0 s, let go at 3.4 s.
    tips = tips_of(hand(time, [(0.0, REST), (1.0, peg), (1.6, peg), (1.8, up), (2.8, up), (3.0, peg), (3.4, peg), (3.6, REST), (12.0, REST)]))
    down = time[fdt.down_at_peg(time, tips, peg, reach, 0.9, 3.5)]
    assert down[0] == pytest.approx(1.0, abs=0.08) and down[-1] == pytest.approx(3.4, abs=0.03) and not ((down > 1.7) & (down < 2.9)).any()
    assert fdt.handled_about(time, tips, peg, reach, 0.9, 3.5) == pytest.approx(2.2, abs=0.05)
    assert len(fdt.down_at_peg(time, np.full_like(tips, np.nan), peg, reach, 0.9, 3.5)) == 0
    assert fdt.handled_about(time, np.full_like(tips, np.nan), peg, reach, 0.9, 3.5) is None
    # The peg before it is handled first, from 4.0 s to 6.7 s and out for longer, with the little finger hanging down
    # beside this one; this one is gripped from 7.0 s and let go at 9.4 s. Its lift stamp goes to the other peg's handling ...
    before = peg - [PITCH, 0.0, 0.0]
    path = [(0.0, REST), (4.0, before), (4.3, before), (4.5, before + [0.0, 0.0, 0.05]), (6.3, before + [0.0, 0.0, 0.05]), (6.5, before), (6.7, before),
            (7.0, peg), (7.6, peg), (7.8, up), (8.8, up), (9.0, peg), (9.4, peg), (9.6, REST), (12.0, REST)]
    tips = tips_of(hand(time, path))
    tips[:, 4] = tips[:, 1] + [PITCH, 0.0, 0.0]
    assert fdt.lift_instant(time, tips, peg, reach, 3.9, 9.5, back_too=True) == pytest.approx(4.3, abs=0.03)
    # ... while the middle of the fingers' time at it comes after the other peg was lifted and seated: at the edge of its own handling.
    assert fdt.handled_about(time, tips, peg, reach, 3.9, 9.5) == pytest.approx(0.5 * (3.9 + 9.4), abs=0.03)


AT_PEG = PEG + [0.06, 0.0, 0.05]  # where the palm is while the fingers hold that peg
EDGE_X = 0.50  # the block ends here: a palm at a smaller x is over the board


def palm_path(time, *legs, noise=0.0, seed=3):
    """The middle of a palm that moves in straight lines between (instant, point) pairs."""
    at, points = np.array([leg[0] for leg in legs]), np.array([leg[1] for leg in legs], dtype=float)
    path = np.stack([np.interp(time, at, points[:, k]) for k in range(3)], axis=1)
    return path + np.random.default_rng(seed).normal(0.0, noise, path.shape)


def onset(time, palm, lifted_s, touched_s=None):
    """When the reach began, how that was told, and until when the hand paused over the board, if it did."""
    found = fdt.reach_onset(time, palm, palm[:, 0] < EDGE_X, PEG, lifted_s, lifted_s - 0.3 if touched_s is None else touched_s)
    return None if found is None else (found[0], found[1], found[2:])


def test_a_hand_is_at_rest_when_its_palm_has_stayed_in_one_place():
    time = np.arange(0.0, 6.0, 1.0 / 60.0)
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.5, AT_PEG), (6.0, AT_PEG), noise=0.002)
    rested = fdt.at_rest(time, palm)
    # Not before it has been watched for half a second, and not once it has moved 2 cm.
    assert not rested[time < 0.49].any() and rested[(time > 0.52) & (time < 2.0)].all()
    assert not rested[(time > 2.1) & (time < 2.9)].any() and rested[time > 3.1].all()
    # A gap in tracking is not a rest, nor is any half second that holds one.
    palm[(time > 1.0) & (time < 1.1)] = np.nan
    assert not fdt.at_rest(time, palm)[(time > 1.0) & (time < 1.55)].any()
    assert not fdt.at_rest(time[:10], palm[:10]).any()


def test_the_reach_begins_where_the_resting_hand_sets_off():
    time = np.arange(0.0, 6.0, 1.0 / 60.0)
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.5, AT_PEG), (6.0, AT_PEG), noise=0.002)
    earliest, latest, how = onset(time, palm, lifted_s=4.0)
    assert how == ("left a rest", None)
    assert 1.9 <= earliest <= 2.05 and 2.0 <= latest <= 2.1


def test_fumbling_at_the_peg_does_not_move_the_start_of_the_reach():
    time = np.arange(0.0, 9.0, 1.0 / 60.0)
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.5, AT_PEG), (9.0, AT_PEG))
    busy = (time > 2.5) & (time < 8.0)
    palm[busy, 2] += 0.015 * np.sin(6.0 * time[busy])  # five seconds of getting hold of the peg
    earliest, latest, _ = onset(time, palm, lifted_s=8.0)
    assert 1.9 <= earliest <= 2.05 and 2.0 <= latest <= 2.1


def test_a_pause_over_the_board_is_not_a_resting_place():
    time = np.arange(0.0, 8.0, 1.0 / 60.0)
    hover = PEG + [0.05, 0.10, 0.12]
    # The hand comes over the board, hangs there for a second, and only then takes the peg.
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.6, hover), (3.6, hover), (3.9, AT_PEG), (8.0, AT_PEG), noise=0.002)
    earliest, latest, (how, paused_until) = onset(time, palm, lifted_s=5.0, touched_s=3.8)
    assert how == "left a rest" and 1.9 <= earliest <= 2.05 and 2.0 <= latest <= 2.1
    # The pause is still reported: it may have been a wait for the start signal.
    assert paused_until == pytest.approx(3.63, abs=0.04)
    # A hand that has been over the board all along set off from where it paused there.
    palm[time < 2.6] = hover
    earliest, latest, how = onset(time, palm, lifted_s=5.0, touched_s=3.8)
    assert how == ("left a rest", None) and 3.5 <= earliest <= 3.65 and 3.6 <= latest <= 3.7
    # First tracked on its way to the board, it did not set off from the pause either; the pause is reported as before.
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.6, hover), (3.6, hover), (3.9, AT_PEG), (8.0, AT_PEG), noise=0.002)
    palm[time < 2.2] = np.nan
    earliest, latest, (how, paused_until) = onset(time, palm, lifted_s=5.0, touched_s=3.8)
    assert how == "first tracked" and earliest == pytest.approx(2.2, abs=0.02) and latest <= 2.3
    assert paused_until == pytest.approx(3.63, abs=0.04)
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.6, hover), (3.6, hover), (3.9, AT_PEG), (8.0, AT_PEG), noise=0.002)
    palm[time < 2.6] = hover
    # Holding the peg before lifting it is not such a pause. A hand that is at the board from where its track begins was not
    # seen coming at all: it may have waited there for any part of the time until the lift.
    palm[time < 3.9] = AT_PEG
    earliest, latest, how = onset(time, palm, lifted_s=5.0, touched_s=0.5)
    assert how == ("first tracked at the board", None) and earliest == time[0] and latest == pytest.approx(5.0, abs=0.02)


def test_a_hand_swinging_round_the_board_at_one_distance_is_not_resting():
    time = np.arange(0.0, 8.0, 1.0 / 60.0)
    # In from the lap to 20 cm from the peg, a quarter circle around it at that distance, then in.
    angle = np.interp(time, [0.0, 2.5, 3.5, 8.0], [0.0, 0.0, np.pi / 2, np.pi / 2])
    radius = np.interp(time, [0.0, 2.0, 2.5, 3.5, 4.0, 8.0], [0.50, 0.50, 0.20, 0.20, 0.07, 0.07])
    palm = PEG + np.stack([radius * np.cos(angle), radius * np.sin(angle), np.full(len(time), 0.05)], axis=1)
    earliest, latest, how, _ = fdt.reach_onset(time, palm, np.zeros(len(time), dtype=bool), PEG, 6.0, 5.0)
    assert how == "left a rest" and 1.9 <= earliest <= 2.05 and 2.0 <= latest <= 2.1


def test_a_hand_first_tracked_on_its_way_is_said_to_have_been_under_way():
    time = np.arange(0.0, 6.0, 1.0 / 60.0)
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.5, AT_PEG), (6.0, AT_PEG))
    palm[time < 2.2] = np.nan
    earliest, latest, (how, _) = onset(time, palm, lifted_s=4.0)
    assert how == "first tracked" and earliest == pytest.approx(2.2, abs=0.02) and latest <= 2.3
    # Watched resting for a second first, it is an ordinary start again.
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.5, AT_PEG), (6.0, AT_PEG))
    palm[time < 1.0] = np.nan
    assert onset(time, palm, lifted_s=4.0)[2] == ("left a rest", None)


def test_an_earlier_visit_or_a_long_gap_in_tracking_ends_the_search_for_the_start():
    time = np.arange(0.0, 10.0, 1.0 / 60.0)
    # At the peg, away to rest, and back again: the second reach is the one asked for.
    palm = palm_path(time, (0.0, REST), (0.5, REST), (1.0, AT_PEG), (2.0, AT_PEG), (3.0, REST), (5.0, REST), (5.5, AT_PEG), (10.0, AT_PEG))
    earliest, latest, _ = onset(time, palm, lifted_s=7.0)
    assert 4.9 <= earliest <= 5.05 and 5.0 <= latest <= 5.1
    # Lost from sight for three tenths of a second as it sets off: it left its rest some time in that gap.
    lost = palm.copy()
    lost[(time > 4.95) & (time < 5.25)] = np.nan
    earliest, latest, (how, _) = onset(time, lost, lifted_s=7.0)
    assert how == "left a rest" and earliest == pytest.approx(4.95, abs=0.02) and latest == pytest.approx(5.25, abs=0.02)
    # Lost for a second, it may have rested unseen: all that is known is when it came back into view.
    lost[(time > 4.5) & (time < 5.25)] = np.nan
    earliest, latest, (how, _) = onset(time, lost, lifted_s=7.0)
    assert how == "first tracked" and earliest == pytest.approx(5.25, abs=0.02)
    assert onset(time, np.full_like(palm, np.nan), lifted_s=7.0) is None


def test_a_hand_that_is_brought_near_and_waits_is_timed_from_the_end_of_the_wait():
    time = np.arange(0.0, 8.0, 1.0 / 60.0)
    table = PEG + [0.20, 0.05, 0.03]  # beside the board
    # From the lap to the table by 1.5 s, two and a half seconds of waiting there, then the reach.
    palm = palm_path(time, (0.0, REST), (1.0, REST), (1.5, table), (4.0, table), (4.5, AT_PEG), (8.0, AT_PEG), noise=0.002, seed=5)
    earliest, latest, how = onset(time, palm, lifted_s=6.0)
    assert how == ("left a rest", None)
    assert 3.9 <= earliest <= 4.1 and 4.0 <= latest <= 4.15


def test_a_hand_nudged_where_it_lies_has_not_set_off():
    time = np.arange(0.0, 8.0, 1.0 / 60.0)
    # Pushed a centimeter and a half aside a second before it reaches.
    palm = palm_path(time, (0.0, REST), (2.9, REST), (3.0, REST + [0.0, 0.015, 0.0]), (4.0, REST + [0.0, 0.015, 0.0]), (4.5, AT_PEG), (8.0, AT_PEG), noise=0.002)
    earliest, latest, _ = onset(time, palm, lifted_s=6.0)
    assert 3.9 <= earliest <= 4.1 and 4.0 <= latest <= 4.15


def test_a_short_stop_on_the_way_is_part_of_the_reach():
    time = np.arange(0.0, 8.0, 1.0 / 60.0)
    half_way = 0.5 * (REST + AT_PEG)
    # Halfway there the hand stops for three tenths of a second, less than a stopwatch could resolve.
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.4, half_way), (2.7, half_way), (3.0, AT_PEG), (8.0, AT_PEG))
    earliest, latest, _ = onset(time, palm, lifted_s=5.0)
    assert 1.9 <= earliest <= 2.05 and 2.0 <= latest <= 2.1
    # Stopped there for a full second, it is taken to have set off from there.
    palm = palm_path(time, (0.0, REST), (2.0, REST), (2.4, half_way), (3.4, half_way), (3.7, AT_PEG), (8.0, AT_PEG))
    earliest, latest, _ = onset(time, palm, lifted_s=5.0)
    assert 3.3 <= earliest <= 3.45 and 3.4 <= latest <= 3.5


def test_a_hand_that_never_rests_is_timed_from_its_last_turn_toward_the_peg():
    time = np.arange(0.0, 8.0, 1.0 / 60.0)
    # Never still: it swings toward the board, back out again, and then goes for the peg.
    near, far = REST + [-0.25, 0.0, 0.0], REST + [0.05, 0.0, 0.0]
    palm = palm_path(time, (0.0, REST), (1.0, near), (2.0, far), (2.6, AT_PEG), (8.0, AT_PEG))
    earliest, latest, how = onset(time, palm, lifted_s=5.0)
    assert how == ("turned toward the peg", None)
    assert 1.95 <= earliest <= 2.02 and 2.0 <= latest <= 2.1


def test_drawing_back_from_the_peg_once_over_the_board_is_not_a_new_approach():
    time = np.arange(0.0, 8.0, 1.0 / 60.0)
    # Into view at 1 s and straight to the peg; there the hand draws back 4 cm, closes on the peg again and lifts it.
    back = AT_PEG + [0.04, 0.0, 0.0]
    palm = palm_path(time, (0.0, REST), (1.0, REST), (1.5, AT_PEG), (1.9, AT_PEG), (2.3, back), (2.6, AT_PEG), (8.0, AT_PEG))
    palm[time < 1.2] = np.nan
    earliest, latest, how = onset(time, palm, lifted_s=3.0, touched_s=1.4)
    assert how == ("first tracked", None) and earliest == pytest.approx(1.2, abs=0.02) and latest <= 1.3


# ---------------------------------------------------------------------------------
# From readings to a result
# ---------------------------------------------------------------------------------


def apparatus(n=2):
    """A board of n x n pegs as ``locate`` describes it."""
    xy = np.array([[0.40 + c * PITCH, 0.10 + r * PITCH] for r in range(n) for c in range(n)])
    sites = np.column_stack([xy, np.full(len(xy), TOP)])
    (x0, y0), (x1, y1) = xy.min(axis=0) - 0.03, xy.max(axis=0) + 0.03
    outline = [[x0, y0, BLOCK], [x1, y0, BLOCK], [x1, y1, BLOCK], [x0, y1, BLOCK], [x0, y0, BLOCK]]
    return {"sites": sites.tolist(), "pitch_m": PITCH, "peg_top_radius_m": RADIUS, "block_top_m": BLOCK,
            "display": {"sites": sites.tolist(), "outline": outline}}


def handling(order, first_arrival=2.0, grasp=0.3, out=0.8, release=0.2, pause=0.3):
    """When each peg is handled: {site: (arrive, lift, back, leave)} for pegs taken one after another."""
    plan, t = {}, first_arrival
    for site in order:
        plan[site] = (t, t + grasp, t + grasp + out, t + grasp + out + release)
        t = plan[site][3] + pause
    return plan


def plan_time(plan, site, what):
    return plan[site][("arrive", "lift", "back", "leave").index(what)]


def readings(time, n_sites, *passes, see_hole=True):
    """What a camera reads while pegs are handled, pass after pass.

    Each pass is ``(plan, face)``: the pegs handled as in ``plan`` come back showing
    ``face``; a plan alone means face B. A peg is hidden from the moment the fingers
    arrive until just after it has left, its hole is seen empty while it is out, and
    it is hidden again until the fingers let go. All pegs start with face A up.
    """
    steps = {site: [(0.0, FACE_A)] for site in range(n_sites)}
    for one in passes:
        plan, face = one if isinstance(one, tuple) else (one, FACE_B)
        for site, (arrive, lift, back, leave) in plan.items():
            steps[site] += [(arrive, UNKNOWN), (lift + 0.1, ABSENT if see_hole else UNKNOWN), (back - 0.1, UNKNOWN), (leave, face)]
    return np.stack([states(time, *steps[site]) for site in range(n_sites)], axis=1)


def working_hand(time, sites, *plans, rest_between=True, via=(), **how):
    """A hand that rests, sets off half a second before its first peg and handles the pegs as planned.

    ``sites`` gives the peg tops, by site or per plan. Between two plans the hand
    goes back to rest unless told to go straight on. ``via`` holds (instant, point)
    pairs it passes on its way to the very first peg, setting off half a second
    before the first of them.
    """
    plans = [plan for plan in plans if plan]
    if not plans:
        return hand(time, [(0.0, REST), (time[-1] + 1.0, REST)], **how)
    path = [(0.0, REST)]
    for n, plan in enumerate(plans):
        visits = sorted(plan.items(), key=lambda item: item[1][0])
        if n == 0 and via:
            path += [(via[0][0] - 0.5, REST), *via]
        elif n == 0 or rest_between:
            path.append((visits[0][1][0] - 0.5, REST))
        for site, (arrive, lift, back, leave) in visits:
            peg, up = np.asarray(sites[site]), np.asarray(sites[site]) + [0.0, 0.0, 0.05]
            path += [(arrive, peg), (lift, peg), (lift + 0.15, up), (back - 0.15, up), (back, peg), (leave, peg)]
        if n == len(plans) - 1 or rest_between:
            path.append((path[-1][0] + 0.5, REST))
    path.append((time[-1] + 1.0, REST))
    return hand(time, path, **how)


def whole(time):
    """The board found in one place for the whole of the readings."""
    return [{"from_s": 0.0, "to_s": float(time[-1] + STEP), "shift_m": [0.0, 0.0], "turn_rad": 0.0}]


def interpret(time, view, skeleton, board=None, review=None, stayed=None, cameras=2, limit=fdt.TIME_LIMIT_S):
    views = {f"camera {k}": view.copy() for k in range(cameras)}
    return fdt.interpret(time, views, skeleton, board or apparatus(), review or {}, True, whole(time) if stayed is None else stayed, limit)


def run(order=(2, 3, 1, 0), duration=10.0, review=None, cameras=2, hands="one", n=2, plan=None, **reading):
    """Interpret a scripted test on an n x n board. Returns the result and the plan it followed."""
    board = apparatus(n)
    time = timeline(duration)
    plan = plan or handling(order)
    view = readings(time, n * n, plan, **reading)
    skeleton = Skeleton3D(time=time, hands=[] if hands == "none" else [working_hand(time, board["sites"], plan)])
    return interpret(time, view, skeleton, board, review, cameras=cameras), plan


def test_a_complete_test_is_read_peg_by_peg():
    result, plan = run()
    assert [(e.kind, e.site) for e in result.events] == [(kind, site) for site in (2, 3, 1, 0) for kind in ("lift", "turn")]
    assert all(e.confidence == CONFIRMED and e.hand == "right" and e.earliest <= e.time <= e.latest for e in result.events)
    for event in result.events:
        arrive, lift, back, leave = plan[event.site]
        if event.kind == "lift":
            # Timed by the fingers leaving the peg, inside the span in which the peg was hidden.
            assert event.time == pytest.approx(lift, abs=0.04) and event.earliest < arrive and event.latest > lift
            assert event.evidence["timed_by"] == "fingers starting to rise from the peg"
        else:
            assert event.time == pytest.approx(leave, abs=STEP) and event.earliest < back
    assert result.apparatus["turn_order"] == [2, 3, 1, 0]
    assert (result.working_hand, result.working_hand_index) == ("right", 0)

    trial = result.trial
    assert (trial.status, trial.progress) == ("completed", "4 of 4 pegs turned")
    # The hand sets off half a second before it is at the first peg.
    assert trial.start == pytest.approx(1.5, abs=0.06) and trial.start_span[0] <= trial.start <= trial.start_span[1]
    assert trial.end == pytest.approx(plan[0][3], abs=STEP)
    assert (trial.start_source, trial.end_source) == ("auto", "auto")
    assert result.outcome.value == pytest.approx(trial.end - trial.start, abs=0.01)
    # No start signal is recorded, so the score is an estimate and says why.
    assert result.outcome.status == ESTIMATED and "start signal" in result.outcome.reasons[0]
    assert result.outcome_label == "Time to turn all pegs"

    # A reason says what lowers a value's status; the number of peg places is a count of its own.
    assert result.counts["pegs_turned"] == Value(4.0, "pegs") and result.counts["peg_places"] == Value(4.0, "pegs")
    assert result.notes == ["The board found has 4 peg places; the standard test has 16."]
    # Two cameras measured the size of the hand that did it: the patient's.
    assert result.attempts == [{"start": trial.start, "end": trial.end, "status": "completed", "progress": "4 of 4 pegs turned", "by": "patient"}]

    runs = result.site_states[2]
    assert runs[0][2] == "face A up" and runs[-1][2] == "face B up" and runs[-1][1] == pytest.approx(10.0, abs=STEP)
    assert {name for _, _, name in runs} == {"face A up", "cannot tell", "peg absent", "face B up"}
    assert set(result.apparatus["camera_site_states"]) == {"camera 0", "camera 1"}
    assert result.to_dict()["site_states"]["2"] == runs


def test_what_is_written_out_is_rounded_and_names_what_it_rests_on():
    result, _ = run()
    written = result.to_dict()["events"]
    for event in written:
        assert all(round(event[key], 3) == event[key] for key in ("time", "earliest", "latest"))
        assert all(round(value, 3) == value for value in event["evidence"].values() if isinstance(value, float))
    turn = next(e for e in written if e["kind"] == "turn")
    assert set(turn["evidence"]) == {"before", "after", "seen_from_s", "seen_until_s", "seen_by", "timed_by", "hand_gap_mm", "order"}
    assert turn["evidence"]["seen_by"] == ["camera 0", "camera 1"] and turn["evidence"]["hand_gap_mm"] <= 15


def test_the_order_is_reported_as_it_was_not_as_the_protocol_has_it():
    result, _ = run(order=(0, 3, 1, 2))
    assert result.apparatus["turn_order"] == [0, 3, 1, 2]
    assert [e.evidence["order"] for e in result.events if e.kind == "turn"] == [1, 2, 3, 4]


def test_a_recording_that_ends_with_a_peg_out_is_not_a_finished_test():
    result, plan = run(duration=plan_time(handling((2, 3, 1, 0)), 0, "back") - 0.3)
    assert result.trial.status == "recording ended" and result.trial.end is None
    assert result.counts["pegs_turned"].value == 3.0
    assert result.outcome.value is None and "3 of 4" in result.outcome.reasons[0]
    assert [(e.kind, e.site) for e in result.events][-1] == ("lift", 0)


def test_a_patient_who_stops_early_is_told_apart_from_a_recording_that_ends():
    result, _ = run(order=(2, 3))
    assert result.trial.status == "stopped early" and result.trial.progress == "2 of 4 pegs turned"
    assert result.outcome.status == UNAVAILABLE and result.trial.end is None
    assert result.counts["pegs_turned"].value == 2.0
    assert result.attempts[0]["status"] == "stopped early"


def test_nothing_handled_nothing_found():
    result, _ = run(order=())
    assert result.events == [] and result.attempts == [] and result.trial.status == "not found"
    assert result.outcome.status == UNAVAILABLE and result.working_hand is None
    assert result.outcome.reasons == ["No peg was seen being lifted or turned."]


def test_a_test_already_under_way_has_no_start():
    board, time = apparatus(), timeline(10.0)
    plan = handling((3, 1, 0))
    view = readings(time, 4, plan)
    view[:, 2] = FACE_B  # turned before the recording began
    result = interpret(time, view, Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan)]))
    assert result.trial.start is None and "already begun" in result.trial.start_rule
    assert result.trial.status == "completed" and result.trial.progress == "3 of 4 pegs turned"
    assert result.outcome.value is None and "already begun" in result.outcome.reasons[0]
    assert result.counts["pegs_turned"].value == 3.0
    # Places are counted from 1 where a person reads them: site 2 is the third place.
    assert any("already turned at the start: place 3" in note for note in result.notes)
    # A peg that is out of its hole when the recording begins and comes back turned is reported once, as that.
    view = readings(time, 4, plan)
    view[time < 1.0, 2], view[time >= 1.0, 2] = ABSENT, FACE_B
    result = interpret(time, view, Skeleton3D(time=time, hands=[]))
    assert "The test seems to have begun before the recording: already out of its hole at the start: place 3." in result.notes
    assert result.trial.start is None and result.trial.progress == "3 of 4 pegs turned"


def test_one_camera_confirms_nothing_and_is_a_reason_only_where_nothing_else_is():
    result, _ = run(cameras=1)
    assert all(e.confidence == SINGLE for e in result.events)
    # The quality panel says of the whole recording that one camera alone was used. The time, an estimate for its start
    # already, leaves it at that, as does the rate worked out from it; the pegs turned are an estimate for this alone.
    assert result.outcome.status == ESTIMATED and fdt.ONE_CAMERA not in result.outcome.reasons
    assert result.counts["pegs_turned"] == Value(4.0, "pegs", ESTIMATED, [fdt.ONE_CAMERA])
    assert result.counts["pegs_per_second"].status == ESTIMATED and fdt.ONE_CAMERA not in result.counts["pegs_per_second"].reasons
    # No note mentions it, with or without a time.
    stopped, _ = run(order=(2, 3), cameras=1)
    assert stopped.outcome.value is None and fdt.ONE_CAMERA not in result.notes + stopped.notes
    # A time from a start the clinician set is an estimate for the single camera alone, and so is all worked out from it.
    timed, _ = run(cameras=1, review={"trial_start_s": 1.0, "penalties": {"supination": 0, "board_touch": 0, "drop": 0}})
    for value in (timed.outcome, timed.counts["total_with_penalties_s"], timed.counts["pegs_per_second"]):
        assert (value.status, value.reasons) == (ESTIMATED, [fdt.ONE_CAMERA])
    # With the end set as well the time is measured; the rate still rests on the pegs turned, and is an estimate as they are.
    both, _ = run(cameras=1, review={"trial_start_s": 1.0, "trial_end_s": 9.5, "penalties": {"supination": 0, "board_touch": 0, "drop": 0}})
    assert (both.counts["total_with_penalties_s"].status, both.counts["total_with_penalties_s"].reasons) == (MEASURED, [])
    assert (both.counts["pegs_per_second"].status, both.counts["pegs_per_second"].reasons) == (ESTIMATED, [fdt.ONE_CAMERA])


def test_what_only_one_of_two_cameras_saw_is_not_confirmed():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    front, side = readings(time, 4, plan), readings(time, 4, plan, see_hole=False)
    side[time > plan[0][3], 0] = UNKNOWN  # the last peg stays hidden from the side camera
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan)])
    result = fdt.interpret(time, {"front": front, "side": side}, skeleton, board, {}, True, whole(time))
    by = {(e.kind, e.site): e for e in result.events}
    assert by[("lift", 2)].confidence == SINGLE and by[("lift", 2)].evidence["seen_by"] == ["front"]
    assert by[("turn", 2)].confidence == CONFIRMED
    assert by[("turn", 0)].confidence == SINGLE
    assert result.counts["pegs_turned"] == Value(4.0, "pegs", ESTIMATED, ["1 of the turned pegs was seen turned by one camera only."])
    assert "Only one camera saw the last peg turned." in result.outcome.reasons
    # The rate lists the reasons of the time and then those of the count, each once.
    counts = result.counts
    assert counts["pegs_per_second"].reasons == counts["total_with_penalties_s"].reasons + counts["pegs_turned"].reasons


def test_pegs_never_seen_out_of_their_holes_are_still_lifted_before_they_are_back():
    # The hand hides every hole while its peg is out: each lift is inferred, and timed by the fingers.
    result, plan = run(see_hole=False)
    assert [(e.kind, e.site) for e in result.events] == [(kind, site) for site in (2, 3, 1, 0) for kind in ("lift", "turn")]
    for lift in (e for e in result.events if e.kind == "lift"):
        assert lift.confidence == INFERRED and lift.evidence["timed_by"] == "fingers starting to rise from the peg"
        # The fingers are as low when they seat the peg as when they grip it; the lift is the first of the two.
        assert lift.time == pytest.approx(plan_time(plan, lift.site, "lift"), abs=0.04)
    assert result.trial.status == "completed" and result.apparatus["turn_order"] == [2, 3, 1, 0]


def test_pegs_whose_turns_were_hidden_are_put_in_order_by_when_they_were_in_the_hand():
    board, time = apparatus(), timeline(12.0)
    # Peg 3 is out for long and peg 2, taken after it, only briefly. The hand hides peg 2 from the moment it comes to peg 3.
    plan = {3: (2.0, 2.3, 3.8, 4.0), 2: (4.3, 4.6, 5.2, 5.4), 0: (5.7, 6.0, 6.8, 7.0), 1: (7.3, 7.6, 8.4, 8.6)}
    view = readings(time, 4, plan, see_hole=False)
    view[(time >= plan[3][0]) & (time < plan[2][3]), 2] = UNKNOWN
    track = working_hand(time, board["sites"], plan)
    # While the other fingers hold a peg, the little finger hangs down beside the peg one place to the left of it.
    track.xyz[:, 20] = track.xyz[:, 8] - [PITCH, 0.0, 0.0]
    result = interpret(time, view, Skeleton3D(time=time, hands=[track]))
    lifts = {e.site: e for e in result.events if e.kind == "lift"}
    assert all(lift.confidence == INFERRED for lift in lifts.values())
    # Fingers were down at peg 2 while peg 3 was gripped and while it was seated, and again for its own turn. They were
    # away from it longest while peg 3 was out, so that is where its lift is stamped: at the lift of peg 3.
    assert lifts[2].time == pytest.approx(plan[3][1], abs=0.04) and lifts[3].time == pytest.approx(plan[3][1], abs=0.04)
    # It was still in the hand after peg 3, and the order says so.
    assert lifts[3].evidence["handled_about_s"] == pytest.approx(0.5 * (plan[3][0] + plan[3][3]), abs=0.04)
    assert lifts[2].evidence["handled_about_s"] == pytest.approx(0.5 * (plan[3][0] + plan[2][3]), abs=0.04)
    assert result.apparatus["turn_order"] == [3, 2, 0, 1]
    assert [e.evidence["order"] for e in sorted((e for e in result.events if e.kind == "turn"), key=lambda e: e.site)] == [3, 4, 2, 1]
    # A lift the board timed itself, by the hole seen empty, needs no such instant.
    seen, _ = run()
    assert not any("handled_about_s" in e.evidence for e in seen.events)


def test_cameras_that_name_the_faces_the_other_way_round_still_agree():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    view = readings(time, 4, plan)
    other = np.array([UNKNOWN, FACE_B, FACE_A, ABSENT], dtype=np.int8)[view]
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan)])
    result = fdt.interpret(time, {"a": view, "b": other}, skeleton, board, {}, True, whole(time))
    assert all(e.confidence == CONFIRMED for e in result.events) and result.trial.status == "completed"
    # "Face A" is the face the pegs start with, whatever a camera called it.
    assert result.site_states[0][0][2] == "face A up"
    assert interpret(time, other, skeleton).site_states[0][0][2] == "face A up"


def test_a_peg_that_comes_back_unturned_is_offered_as_a_possible_drop():
    board, time = apparatus(), timeline(12.0)
    plan = handling((2, 3, 1, 0))
    again = handling((2,), first_arrival=plan[0][3] + 0.3)
    # Peg 2 is put back as it was, and turned once the others are done.
    view = readings(time, 4, ({2: plan[2]}, FACE_A), {site: plan[site] for site in (3, 1, 0)}, again)
    result = interpret(time, view, Skeleton3D(time=time, hands=[]))
    at_2 = [e for e in result.events if e.site == 2]
    assert [e.kind for e in at_2] == ["lift", "replace", "lift", "turn"]
    assert any("possible dropped peg" in flag for flag in at_2[1].flags)
    assert result.apparatus["turn_order"] == [3, 1, 0, 2] and result.trial.status == "completed"
    assert len(result.attempts) == 1
    # The suggestion changes no number.
    assert "penalty_drop" not in result.counts


def test_without_a_tracked_hand_the_board_is_still_read():
    result, plan = run(hands="none")
    assert [(e.kind, e.site) for e in result.events] == [(kind, site) for site in (2, 3, 1, 0) for kind in ("lift", "turn")]
    assert all(e.hand is None for e in result.events) and result.working_hand is None
    first = result.events[0]
    assert first.time == pytest.approx(0.5 * (first.earliest + first.latest), abs=0.001) and first.evidence["timed_by"] == "middle of the span"
    # The start falls back to the last sight of the first peg untouched, and says so.
    assert result.trial.start == pytest.approx(plan[2][0], abs=2 * STEP) and "no hand was tracked" in result.trial.start_rule
    assert result.outcome.status == ESTIMATED and "no hand was tracked" in result.outcome.reasons[0]


def test_a_hand_of_unknown_side_still_times_the_test():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan, side="unknown")])
    result = interpret(time, readings(time, 4, plan), skeleton)
    assert all(e.hand is None for e in result.events) and result.working_hand is None
    assert result.trial.start == pytest.approx(1.5, abs=0.06)
    assert result.events[0].evidence["timed_by"] == "fingers starting to rise from the peg"


def test_a_hand_first_tracked_while_already_moving_gives_a_start_that_says_so():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan, seen_from=1.7)])
    result = interpret(time, readings(time, 4, plan), skeleton)
    assert result.trial.start == pytest.approx(1.7, abs=STEP) and "first tracked" in result.trial.start_rule
    assert "first tracked" in result.outcome.reasons[0]


def test_a_pause_over_the_board_on_the_way_to_the_first_peg_is_said_with_what_it_may_mean():
    board, time = apparatus(), timeline(12.0)
    plan = handling((2, 3, 1, 0), first_arrival=4.0)
    hover = np.asarray(board["sites"][3]) + [0.0, 0.0, 0.10]
    # Off its rest at 1.5 s, over the board from 2.0 to 3.3 s without touching anything, then to the first peg.
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan, via=[(2.0, hover), (3.3, hover)])])
    result = interpret(time, readings(time, 4, plan), skeleton)
    trial = result.trial
    assert trial.start == pytest.approx(1.5, abs=0.06) and trial.start_rule == "when the hand left its resting place for the first peg"
    # The span reaches to the end of the pause: the test may have been started only then.
    assert trial.start_span[0] <= trial.start and trial.start_span[1] == pytest.approx(3.4, abs=0.1)
    said = [reason for reason in result.outcome.reasons if "paused over the board" in reason]
    assert said == [f"On its way to the first peg the hand paused over the board until {trial.start_span[1]:.1f} s. If the test was started "
                    f"only then, the time is {trial.start_span[1] - trial.start:.1f} s shorter."]
    # A start entered by the clinician settles it.
    result = interpret(time, readings(time, 4, plan), skeleton, review={"trial_start_s": 3.3})
    assert not any("paused" in reason for reason in result.outcome.reasons)
    # A hand that goes straight to the peg leaves nothing to say.
    assert not any("paused" in reason for reason in run()[0].outcome.reasons)


def test_the_clinician_overrules_hand_start_and_end_and_enters_the_penalties():
    review = {"hand": "left", "trial_start_s": 1.0, "trial_end_s": 9.0, "penalties": {"supination": 2, "board_touch": 0, "drop": 1}}
    result, _ = run(review=review)
    trial = result.trial
    assert (trial.start, trial.end, trial.start_source, trial.end_source) == (1.0, 9.0, "clinician", "clinician")
    assert trial.start_span == (1.0, 1.0) and trial.end_span == (9.0, 9.0)
    assert result.working_hand == "left"
    assert (result.outcome.value, result.outcome.status) == (8.0, MEASURED)
    counts = result.counts
    assert (counts["penalty_supination"].value, counts["penalty_board_touch"].value, counts["penalty_drop"].value) == (2.0, 0.0, 1.0)
    assert counts["total_with_penalties_s"].value == pytest.approx(8.0 + 2 * 5.0 + 10.0)
    assert any("paused while a dropped peg is fetched" in note for note in result.notes)
    # The tracked hand was taken for a right one. The clinician's choice is final: it is neither asked about again nor held
    # against the score.
    assert result.checks == [] and not any("right" in note for note in result.notes)
    # The hand that was seen at the pegs is still the one followed.
    assert result.working_hand_index == 0
    # Only one of the two overruled: the other stays the detector's, and the score an estimate.
    result, plan = run(review={"trial_end_s": 9.0})
    assert result.trial.start_source == "auto" and result.outcome.status == ESTIMATED
    assert result.outcome.value == pytest.approx(9.0 - result.trial.start, abs=0.01)
    # A review saved without penalties holds zeros: the total is then the time itself.
    result, _ = run(review={"penalties": {"supination": 0, "board_touch": 0, "drop": 0}})
    assert result.counts["total_with_penalties_s"].value == result.outcome.value


def test_the_start_and_end_the_clinician_sets_bound_what_is_counted():
    plan = handling((2, 3, 1, 0))
    # The end is set between the second peg and the third: by the clinician's word the test ended with two pegs turned.
    result, _ = run(review={"trial_end_s": plan[3][3] + 0.1})
    trial = result.trial
    assert (trial.status, trial.progress, trial.end) == ("stopped early", "2 of 4 pegs turned (2 turned after the end that was set)", plan[3][3] + 0.1)
    assert result.counts["pegs_turned"].value == 2.0 and result.apparatus["turn_order"] == [2, 3]
    assert (result.outcome.value, result.outcome.status) == (None, UNAVAILABLE)
    assert result.outcome.reasons == ["Only 2 of 4 pegs were turned by the end that the clinician set, so there is no time for the whole board.",
                                      "Turned after the end: place 1, 2."]
    assert result.counts["pegs_per_second"].value is None and result.counts["pegs_per_second"].reasons == result.outcome.reasons
    # Said once, with the score.
    assert not any("place 1, 2" in note for note in result.notes)
    # Only the turns that count have a place in the order.
    assert [e.evidence.get("order") for e in result.events if e.kind == "turn"] == [1, 2, None, None]
    # An end set while the last peg was hidden as it came back takes nothing away: it may have been back by then.
    result, _ = run(review={"trial_end_s": plan[0][3] - 0.15})
    assert result.trial.status == "completed" and result.counts["pegs_turned"].value == 4.0
    assert result.outcome.value == pytest.approx(plan[0][3] - 0.15 - result.trial.start, abs=0.01)
    # An end set while its hole was still seen empty leaves that peg unturned.
    result, _ = run(review={"trial_end_s": plan[0][3] - 0.5})
    assert (result.trial.status, result.trial.progress) == ("stopped early", "3 of 4 pegs turned (1 turned after the end that was set)")
    assert result.outcome.reasons[-1] == "Turned after the end: place 1."
    # A start set after the first peg was back leaves the test short of its beginning: not completed, and no time for the
    # whole board, although every peg shows the turned face at the end.
    result, _ = run(review={"trial_start_s": plan[2][3] + 0.1})
    trial = result.trial
    assert (trial.status, trial.progress) == ("stopped early", "3 of 4 pegs turned (1 turned before the start that was set)")
    assert trial.end == pytest.approx(plan[0][3], abs=STEP) and result.apparatus["turn_order"] == [3, 1, 0]
    assert (result.outcome.value, result.outcome.status, result.counts["pegs_per_second"].value) == (None, UNAVAILABLE, None)
    assert result.outcome.reasons == ["Only 3 of 4 pegs were turned after the start that the clinician set, so there is no time for the whole board.",
                                      "Turned before the start: place 3."]
    assert result.notes == ["The board found has 4 peg places; the standard test has 16."]
    # Both set, and pegs turned outside them at either end.
    result, _ = run(review={"trial_start_s": plan[2][3] + 0.1, "trial_end_s": plan[1][3] + 0.1})
    assert result.trial.progress == "2 of 4 pegs turned (1 turned before the start that was set) (1 turned after the end that was set)"
    assert result.outcome.reasons == ["Only 2 of 4 pegs were turned between the start and the end that the clinician set, so there is no time "
                                      "for the whole board.", "Turned before the start: place 3.", "Turned after the end: place 1."]
    # A start and an end with nothing turned between them: nothing to count, and no time. Nor is there with a start after everything.
    result, _ = run(review={"trial_start_s": 0.3, "trial_end_s": plan[2][1] - 0.2})
    assert (result.trial.status, result.trial.progress, result.outcome.value) == ("stopped early", "0 of 4 pegs turned (4 turned after the end that was set)", None)
    assert result.outcome.reasons[0] == "No peg was turned between the start and the end that the clinician set, so there is no time for the whole board."
    result, _ = run(review={"trial_start_s": plan[0][3] + 0.5})
    assert (result.trial.status, result.outcome.value, result.counts["pegs_per_second"].value) == ("stopped early", None, None)
    assert result.outcome.reasons == ["No peg was turned after the start that the clinician set, so there is no time for the whole board.",
                                      "Turned before the start: place 1, 2, 3, 4."]
    # A start and an end that hold the whole test change nothing but the times.
    result, _ = run(review={"trial_start_s": 1.0, "trial_end_s": plan[0][3] + 0.5})
    assert (result.trial.status, result.trial.progress, result.outcome.status) == ("completed", "4 of 4 pegs turned", MEASURED)


def test_an_end_set_before_the_start_gives_no_time():
    # Every peg is hidden from 2 s to 8 s and then shows the other face: each may have been turned at any time in between.
    time = timeline(10.0)
    view = np.full((len(time), 4), FACE_A, dtype=np.int8)
    view[(time >= 2.0) & (time < 8.0)], view[time >= 8.0] = UNKNOWN, FACE_B
    result = interpret(time, view, Skeleton3D(time=time, hands=[]), review={"trial_start_s": 7.0, "trial_end_s": 3.0})
    assert result.counts["pegs_turned"].value == 4.0 and (result.outcome.value, result.outcome.status) == (None, "unavailable")
    assert result.outcome.reasons == ["The end of the test lies before its start."]
    assert result.counts["pegs_per_second"].value is None


def test_an_upturned_palm_is_offered_as_a_possible_supination():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    view = readings(time, 4, plan)
    cases = (({"palm_up": True}, {}, True), ({}, {}, False), ({"palm_up": True, "side": "unknown"}, {}, False),
             # The clinician's word says which way an unrecognized hand's palm faces, and overrules a wrong guess.
             ({"palm_up": True, "side": "unknown"}, {"hand": "right"}, True), ({"side": "left"}, {"hand": "right"}, False))
    for how, review, expected in cases:
        skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan, **how)])
        result = interpret(time, view, skeleton, review=review)
        flagged = [any("possible supination" in flag for flag in e.flags) for e in result.events if e.kind == "turn"]
        assert flagged == [expected] * 4, (how, review)
        assert all("suggestion" in flag for e in result.events for flag in e.flags)
    # A palm that reads upward at a single instant is an error of the tracking, not a supination.
    flat, turned = working_hand(time, board["sites"], plan), working_hand(time, board["sites"], plan, palm_up=True)
    while_out = np.searchsorted(time, 0.5 * (plan[3][1] + plan[3][2]))
    flat.xyz[while_out] = turned.xyz[while_out]
    result = interpret(time, view, Skeleton3D(time=time, hands=[flat]))
    assert not any("possible supination" in flag for e in result.events for flag in e.flags)
    # Nor is the tilt of a palm whose joints one camera alone placed, by its depth readings, good enough to say so.
    turned.state[:] = ONE_VIEW
    result = interpret(time, view, Skeleton3D(time=time, hands=[turned]))
    assert not any("possible supination" in flag for e in result.events for flag in e.flags)
    assert result.trial.status == "completed" and all(e.hand == "right" for e in result.events)


def helped_at(result):
    return {e.site: any("possible help" in flag for flag in e.flags) for e in result.events if e.kind == "turn"}


def test_another_hand_at_the_board_is_offered_as_possible_help():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    view = readings(time, 4, plan)
    corner = np.asarray(board["sites"][0]) + [-0.02, -0.02, 0.01]  # of the block, across from peg 3
    away = REST + [0.0, 0.5, 0.0]
    helper = hand(time, [(0.0, away), (plan[2][3], away), (plan[3][0], corner), (plan[3][3], corner), (plan[3][3] + 0.3, away), (11.0, away)], side="left")
    result = interpret(time, view, Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan), helper]))
    assert helped_at(result) == {2: False, 3: True, 1: False, 0: False}
    assert result.working_hand == "right"
    # Tracked there at one instant only, it is not a reading.
    out_3 = (time > plan[3][1]) & (time < plan[3][2])
    blink = hand(time, [(0.0, corner), (11.0, corner)], side="left")
    blink.xyz[time != time[out_3][5]] = np.nan
    result = interpret(time, view, Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan), blink]))
    assert not any(helped_at(result).values())


def test_a_second_track_of_the_working_hand_is_not_another_hand():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    view = readings(time, 4, plan)
    # The hand picked up twice, the second time two centimeters beside itself.
    twin = working_hand(time, board["sites"], plan)
    twin.xyz += [0.02, 0.0, 0.0]
    result = interpret(time, view, Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan), twin]))
    assert not any(helped_at(result).values())
    # The hand lost from sight while it holds a peg and followed as a new track from then on.
    first, second = working_hand(time, board["sites"], plan), working_hand(time, board["sites"], plan)
    later = time > 0.5 * (plan[3][1] + plan[3][2])
    first.xyz[later], first.state[later] = np.nan, MISSING
    second.xyz[~later], second.state[~later] = np.nan, MISSING
    result = interpret(time, view, Skeleton3D(time=time, hands=[first, second]))
    assert not any(helped_at(result).values())
    assert result.trial.status == "completed" and [e.hand for e in result.events] == ["right"] * 8


ADULT_SPAN = 0.077  # the adult of the demo recordings
CHILD_SPAN = ADULT_SPAN * 10.0 / 18.0  # a 4-year-old, whose hand is 10 cm long against an adult's 18 cm


@pytest.mark.parametrize("apart_m", [0.04, 0.05])
@pytest.mark.parametrize("cameras", [2, 1])
def test_how_near_another_hand_can_be_goes_by_the_size_of_the_hands(apart_m, cameras):
    # A second track follows the working hand everywhere, its palm 4 or 5 cm from the working hand's. A 4-year-old's
    # two hands lie that close side by side; an adult's cannot without overlapping, so with adult hands it is the
    # working hand found twice. Two cameras measure each hand's size; with one, the size of the recording's hands decides.
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    view = readings(time, 4, plan)
    for span, other_hand in ((CHILD_SPAN, True), (ADULT_SPAN, False)):
        hands = [working_hand(time, board["sites"], plan, span=span), working_hand(time, board["sites"], plan, span=span)]
        hands[1].xyz += [0.0, -apart_m, 0.0]
        result = interpret(time, view, Skeleton3D(time=time, hands=hands if cameras == 2 else seen_by_one_camera(*hands), hand_size_m=span), cameras=cameras)
        assert any(helped_at(result).values()) == other_hand, span


@pytest.mark.parametrize("sizes, recording_size, apart_spans, other_hand", [
    ((ADULT_SPAN, ADULT_SPAN), ADULT_SPAN, 0.78, False),  # the fingers holding a peg taken for a hand of their own
    ((ADULT_SPAN, ADULT_SPAN), ADULT_SPAN, 0.85, True),
    ((CHILD_SPAN, CHILD_SPAN), ADULT_SPAN, 0.9, True),  # an adult's hands elsewhere in the recording make it no larger
    ((CHILD_SPAN, ADULT_SPAN), CHILD_SPAN, 0.9, True),  # an examiner's hand steadying the child's
], ids=["adult's hand twice", "adult's two hands", "child's two hands, an adult's recording", "child's and adult's"])
def test_another_hand_is_told_from_the_working_hand_found_twice_by_the_smaller_hand_s_own_size(sizes, recording_size, apart_spans, other_hand):
    # A second track follows the working hand everywhere, ``apart_spans`` of the smaller hand's span from it. What
    # counts is each hand's own span, as two cameras measured it, and of two hands the smaller's.
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    hands = [working_hand(time, board["sites"], plan, span=sizes[0]), working_hand(time, board["sites"], plan, span=sizes[0])]
    hands[1].xyz += [0.0, -apart_spans * min(sizes), 0.0]
    hands[1].size_m = sizes[1]
    result = interpret(time, readings(time, 4, plan), Skeleton3D(time=time, hands=hands, hand_size_m=recording_size))
    assert any(helped_at(result).values()) == other_hand


def test_a_hand_recognized_as_left_at_some_pegs_and_right_at_others_is_said_for_checking():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    right = working_hand(time, board["sites"], {site: plan[site] for site in (2, 3)})
    left = working_hand(time, board["sites"], {site: plan[site] for site in (1, 0)}, side="left")
    result = interpret(time, readings(time, 4, plan), Skeleton3D(time=time, hands=[right, left]))
    assert [e.hand for e in result.events] == ["right"] * 4 + ["left"] * 4
    assert result.checks == ["The hand at the pegs was recognized as the left one at 4 events and as the right one at 4 events. "
                             "Please check whether both hands were used."]
    assert not any("recognized" in note for note in result.notes)
    # One event is one event.
    one = working_hand(time, board["sites"], {0: plan[0]}, side="left")
    three = working_hand(time, board["sites"], {site: plan[site] for site in (2, 3, 1)})
    lift_only = readings(time, 4, {site: plan[site] for site in (2, 3, 1)})
    lift_only[time >= plan[0][1] + 0.1, 0] = ABSENT  # the last peg is taken out and the recording ends
    lift_only[(time >= plan[0][0]) & (time < plan[0][1] + 0.1), 0] = UNKNOWN
    checks = interpret(time, lift_only, Skeleton3D(time=time, hands=[three, one])).checks
    assert any("as the left one at 1 event and as the right one at 6 events." in check for check in checks)


def test_penalties_not_yet_entered_leave_the_time_as_it_is_and_say_so():
    result, _ = run()
    total, rate = result.counts["total_with_penalties_s"], result.counts["pegs_per_second"]
    not_entered = "No penalties have been entered; this is the time without any."
    assert total.value == result.outcome.value and total.status == ESTIMATED and total.reasons[-1] == not_entered
    assert not any(key.startswith("penalty_") for key in result.counts)
    # The rate is the pegs turned over that total, as trustworthy as the weaker of the two, for the reasons of both.
    assert (rate.unit, rate.status) == ("pegs/s", ESTIMATED) and rate.value == pytest.approx(4.0 / total.value, abs=0.0005)
    assert not_entered in rate.reasons and any("start signal" in reason for reason in rate.reasons)

    # "No penalties" is an entry: the total is then the time itself, and as good as the time.
    review = {"trial_start_s": 1.0, "trial_end_s": 9.0, "penalties": {"supination": 0, "board_touch": 0, "drop": 0}}
    result, _ = run(review=review)
    total, rate = result.counts["total_with_penalties_s"], result.counts["pegs_per_second"]
    assert (total.value, total.status, total.reasons) == (8.0, MEASURED, [])
    assert result.counts["penalty_drop"] == Value(0.0, "times") and (rate.value, rate.status) == (0.5, MEASURED)
    # Penalties lengthen the total and lower the rate.
    result, _ = run(review=review | {"penalties": {"supination": 1, "board_touch": 1, "drop": 1}})
    assert result.counts["total_with_penalties_s"].value == 28.0 and result.counts["pegs_per_second"].value == pytest.approx(4.0 / 28.0, abs=0.0005)

    # Without a time for the whole board there is no total and no rate, for the reason there is no time.
    result, _ = run(order=(2, 3), review={"penalties": {"supination": 0, "board_touch": 0, "drop": 1}})
    total, rate = result.counts["total_with_penalties_s"], result.counts["pegs_per_second"]
    assert (total.value, total.status, rate.value, rate.status) == (None, UNAVAILABLE, None, UNAVAILABLE)
    assert "2 of 4" in rate.reasons[0] and result.counts["penalty_drop"].value == 1.0


def test_a_peg_that_could_not_be_read_at_first_is_not_taken_for_one_turned_before_the_recording():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan)])
    # The third peg's top cannot be read until its hole is seen empty.
    view = readings(time, 4, plan)
    view[time < plan[1][1] + 0.1, 1] = UNKNOWN
    result = interpret(time, view, skeleton)
    assert result.trial.status == "completed" and result.trial.start == pytest.approx(1.5, abs=0.06)
    assert not any("begun before" in note for note in result.notes)
    turned = result.counts["pegs_turned"]
    assert (turned.value, turned.status) == (4.0, ESTIMATED)
    said = [reason for reason in turned.reasons if "assumption" in reason]
    assert len(said) == 1 and said[0].endswith("place 2.") and said[0] in result.outcome.reasons
    lift, turn = [e for e in result.events if e.site == 1]
    assert fdt.UNSEEN_BEFORE in lift.flags and fdt.UNSEEN_BEFORE in turn.flags
    # The fingers show when it was lifted, although the board has no earliest moment for it.
    assert lift.earliest == time[0] and lift.time == pytest.approx(plan[1][1], abs=0.04)
    assert result.apparatus["turn_order"] == [2, 3, 1, 0]
    # The last peg of the test read like that: its return still ends the test.
    view = readings(time, 4, plan)
    view[time < plan[0][3], 0] = UNKNOWN
    result = interpret(time, view, skeleton)
    assert result.trial.status == "completed" and result.trial.end == pytest.approx(plan[0][3], abs=STEP)
    assert result.outcome.status == ESTIMATED and any("place 1." in reason for reason in result.outcome.reasons)


def test_a_hand_resting_on_the_first_peg_before_the_test_costs_neither_the_peg_nor_the_score():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    arrive, lift = plan[2][:2]
    # From the first frame the hand lies on the first peg and hides it; it then turns that peg and goes on.
    worker = working_hand(time, board["sites"], plan)
    worker.xyz[time < arrive] = worker.xyz[np.searchsorted(time, arrive)]
    view = readings(time, 4, plan)
    view[time < arrive, 2] = UNKNOWN
    result = interpret(time, view, Skeleton3D(time=time, hands=[worker]))
    # The peg, first read with its hole empty, is not taken for one that was out before the recording began.
    assert result.trial.status == "completed" and not any("begun before" in note for note in result.notes)
    assert (result.counts["pegs_turned"].value, result.counts["pegs_turned"].status) == (4.0, ESTIMATED)
    assert any("assumption" in reason and reason.endswith("place 3.") for reason in result.outcome.reasons)
    # The hand was not seen setting off. The time runs from the beginning of its track, and the result says by how much it may be too long.
    trial = result.trial
    assert trial.start == time[0] and "already at the board" in trial.start_rule
    assert trial.start_span == (time[0], pytest.approx(lift, abs=0.04))
    waited = trial.start_span[1] - trial.start
    assert (f"The hand then stayed at the board for {waited:.1f} s before it lifted the first peg. If it waited there for the start signal, "
            "the time is up to that much shorter.") in result.outcome.reasons
    assert result.outcome.status == ESTIMATED and result.outcome.value == pytest.approx(trial.end - time[0], abs=0.01)


def test_a_recording_that_begins_with_the_first_peg_in_the_hand_is_not_timed_from_the_second_peg():
    board, time = apparatus(), timeline(10.0)
    sites = np.asarray(board["sites"])
    # The first peg is out of its hole, in the hand that hides its place, when the recording begins. It is first read
    # at 1.5 s, back and turned, when the fingers have already taken up the next peg: that lift is timed at 1.45 s.
    others = handling((3, 1, 0), first_arrival=1.35, grasp=0.1)
    view = readings(time, 4, others, see_hole=False)
    view[time < 1.5, 2], view[time >= 1.5, 2] = UNKNOWN, FACE_B
    path = [(0.0, sites[2] + [0.0, 0.0, 0.05]), (0.9, sites[2] + [0.0, 0.0, 0.05]), (1.0, sites[2]), (1.2, sites[2])]
    for site, (arrive, lift, back, leave) in others.items():
        up = sites[site] + [0.0, 0.0, 0.05]
        path += [(arrive, sites[site]), (lift, sites[site]), (lift + 0.15, up), (back - 0.15, up), (back, sites[site]), (leave, sites[site])]
    result = interpret(time, view, Skeleton3D(time=time, hands=[hand(time, path + [(11.0, REST)])]))
    by = {(e.kind, e.site): e for e in result.events}
    assert by[("lift", 3)].time == pytest.approx(1.45, abs=0.04) and by[("lift", 2)].time == pytest.approx(1.5, abs=STEP)
    # The attempt opened with the peg that was seen back first, not with the lift that carries the earlier time.
    trial = result.trial
    assert trial.status == "completed" and trial.start == time[0]
    assert trial.start_rule == "when the hand was first tracked, already at the board; the test may have begun before that"
    assert any("assumption" in reason and reason.endswith("place 3.") for reason in result.outcome.reasons)


def test_a_stop_within_reach_of_the_first_peg_is_a_pause_at_the_board_wherever_the_palm_is():
    board, time = apparatus(), timeline(12.0)
    # The block hardly wider than its pegs: a hand at a peg on the edge has its palm, and most of its joints, beside the block.
    xy = np.asarray(board["sites"])[:, :2]
    (x0, y0), (x1, y1) = xy.min(axis=0) - 0.012, xy.max(axis=0) + 0.012
    board["display"]["outline"] = [[x0, y0, BLOCK], [x1, y0, BLOCK], [x1, y1, BLOCK], [x0, y1, BLOCK], [x0, y0, BLOCK]]
    plan = handling((3, 1, 0, 2), first_arrival=3.2)
    beside = np.asarray(board["sites"][3]) + [0.03, 0.0, 0.03]
    # From its rest the hand comes to within 4 cm of the first peg, stops there for a second, then takes the peg.
    worker = working_hand(time, board["sites"], plan, via=[(1.9, beside), (2.9, beside)])
    assert not fdt.over_block(worker.xyz, np.asarray(board["display"]["outline"])[:-1])[(time > 2.0) & (time < 2.8)].any()
    result = interpret(time, readings(time, 4, plan), Skeleton3D(time=time, hands=[worker]), board)
    # It is timed from where it rested, and the stop is reported as a pause. A stop short of the board would be timed from the end of the stop.
    trial = result.trial
    assert trial.start == pytest.approx(1.4, abs=0.06) and trial.start_span[1] == pytest.approx(3.05, abs=0.06)
    assert any("paused over the board until" in reason for reason in result.outcome.reasons)


def test_a_first_peg_never_read_before_it_was_handled_and_no_hand_to_time_it_leave_the_start_unknown():
    time = timeline(10.0)
    # The first peg cannot be read until it is back, turned, by which time the second has been taken up.
    plan = {2: (2.0, 2.3, 3.1, 3.3), 3: (3.2, 3.5, 4.3, 4.5), 1: (4.8, 5.1, 5.9, 6.1), 0: (6.4, 6.7, 7.5, 7.7)}
    view = readings(time, 4, plan)
    view[time < plan[2][3], 2] = UNKNOWN
    result = interpret(time, view, Skeleton3D(time=time, hands=[]))
    assert result.trial.status == "completed" and result.trial.start is None and result.trial.end == pytest.approx(7.7, abs=STEP)
    assert result.outcome.reasons == ["The start of the test is not known: the first peg could not be read before it was handled, and no hand was "
                                      "tracked reaching for it."]
    # The clinician can still say when it began.
    result = interpret(time, view, Skeleton3D(time=time, hands=[]), review={"trial_start_s": 1.5})
    assert result.outcome.value == pytest.approx(result.trial.end - 1.5, abs=0.01)


def test_a_peg_that_can_never_be_read_leaves_the_result_in_doubt_rather_than_unfinished():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    view = readings(time, 4, plan)
    view[:, 1] = UNKNOWN
    result = interpret(time, view, Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan)]))
    assert (result.trial.status, result.trial.progress) == ("completed", "3 of 4 pegs turned (1 could not be read)")
    # The time runs to the last turn that was seen, and is not to be relied on.
    assert result.trial.end == pytest.approx(plan[0][3], abs=STEP)
    assert result.outcome.status == UNRELIABLE and result.outcome.value == pytest.approx(result.trial.end - result.trial.start, abs=0.01)
    # The app shows an unreliable value with its first reason alone, so each lists first what makes it unreliable.
    unread = "Could not be read at any time, so it is not known whether its peg was turned: place 2."
    assert result.outcome.reasons[0] == unread and len(result.outcome.reasons) == 2
    assert (result.counts["pegs_turned"].value, result.counts["pegs_turned"].status, result.counts["pegs_turned"].reasons) == (3.0, UNRELIABLE, [unread])
    for key in ("total_with_penalties_s", "pegs_per_second"):
        assert result.counts[key].status == UNRELIABLE and result.counts[key].reasons[0] == unread
    assert "No camera had a clear view at any time of peg place 2." in result.notes
    # A peg seen unturned is another matter: that test was not finished.
    view = readings(time, 4, {site: plan[site] for site in (2, 3, 0)})
    assert interpret(time, view, Skeleton3D(time=time, hands=[])).trial.status == "stopped early"
    # The board is in view at the end if the pegs that can be read are: an unreadable one does not turn it into "the recording ended".
    view = readings(time, 4, {site: plan[site] for site in (2, 3)})
    view[:, 1] = UNKNOWN
    assert interpret(time, view, Skeleton3D(time=time, hands=[])).trial.status == "stopped early"


def test_the_clinics_own_time_limit_is_the_one_applied(monkeypatch):
    board, time = apparatus(), timeline(140.0)
    plan = handling((2, 3, 1, 0), first_arrival=5.0, pause=25.0)  # done after 85 s
    view = readings(time, 4, plan)
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan)])
    assert "pegs_turned_in_time_limit" not in interpret(time, view, skeleton).counts
    result = interpret(time, view, skeleton, limit=60.0)
    # The count's name says what it counts, and the note what the limit was; it is trusted as the pegs turned are.
    in_time, turned = result.counts["pegs_turned_in_time_limit"], result.counts["pegs_turned"]
    assert in_time.value == 3.0 and count_label("pegs_turned_in_time_limit") == "Pegs turned within the time limit"
    assert (in_time.status, in_time.reasons) == (turned.status, turned.reasons)
    assert any("ran past 60 s" in remark and "3 pegs" in remark for remark in result.remarks)
    # ``analyze`` takes the limit from the rules passed to it, and uses its own where they name none.
    monkeypatch.setattr(fdt, "_read_recording", lambda scene, skeleton, apparatus: (time, {"a": view, "b": view.copy()}, True, whole(time)))
    limited = fdt.analyze(None, skeleton, board, {}, {"fdt_time_limit_s": 60.0, "bbt_seconds": 30.0})
    assert limited.counts["pegs_turned_in_time_limit"].value == 3.0
    for rules in (None, {}, {"bbt_seconds": 30.0}):
        assert "pegs_turned_in_time_limit" not in fdt.analyze(None, skeleton, board, {}, rules).counts
    assert "pegs_turned_in_time_limit" not in fdt.analyze(None, skeleton, board, {}).counts


# -- several attempts in one recording ---------------------------------------------


def lift(site, time):
    return Event("lift", time, time, time, site=site)


def turn(site, time, to="face B up"):
    return Event("turn", time, time, time, site=site, evidence={"after": to})


def replace(site, time):
    return Event("replace", time, time, time, site=site, evidence={"after": "face A up"})


ALL_A = {site: "face A up" for site in range(4)}


def test_a_pass_over_the_board_is_over_when_all_pegs_show_one_face_again():
    first = [event for k, site in enumerate((2, 3, 1, 0)) for event in (lift(site, 1.0 + k), turn(site, 1.5 + k))]
    second = [event for k, site in enumerate((2, 3, 1, 0)) for event in (lift(site, 11.0 + k), turn(site, 11.5 + k, "face A up"))]
    assert fdt.split_attempts(first, ALL_A) == [first]
    assert fdt.split_attempts(first + second, ALL_A) == [first, second]
    # One peg turned and turned back, as in a demonstration, before the test.
    shown = [lift(1, 0.1), turn(1, 0.2), lift(1, 0.3), turn(1, 0.4, "face A up")]
    assert fdt.split_attempts(shown + first, ALL_A) == [shown, first]
    # A peg turned twice in the middle of a pass does not end it, nor does one put back unturned.
    slip = first[:4] + [lift(3, 3.6), turn(3, 3.7, "face A up"), lift(3, 3.8), turn(3, 3.9), lift(1, 4.0), replace(1, 4.1)] + first[4:]
    assert fdt.split_attempts(slip, ALL_A) == [slip]
    assert fdt.split_attempts([], ALL_A) == []


def test_a_peg_already_in_the_hand_when_the_board_evens_out_opens_the_next_attempt():
    # The last return of the first pass is seen late, after the next peg has been lifted.
    events = [lift(0, 1.0), turn(0, 1.5), lift(1, 2.0), turn(1, 2.5), lift(2, 3.0), turn(2, 3.5), lift(3, 4.0),
              lift(0, 4.8), turn(3, 4.9), turn(0, 5.5, "face A up")]
    first, second = fdt.split_attempts(events, ALL_A)
    assert [(e.kind, e.site) for e in second] == [("lift", 0), ("turn", 0)]
    assert first[-1] is events[8]


def test_a_test_begun_before_the_recording_is_one_attempt():
    # Two pegs show the turned face from the start; the other two are turned in the recording.
    showing = {0: "face B up", 1: "face B up", 2: "face A up", 3: "face A up"}
    events = [lift(2, 1.0), turn(2, 1.5), lift(3, 2.0), turn(3, 2.5)]
    (attempt,) = fdt.split_attempts(events, showing)
    done = fdt.tally(attempt, showing, 4)
    assert (sorted(done.turned_at), done.done_before, done.waiting) == ([2, 3], [0, 1], [])


def test_the_tally_of_an_attempt_says_which_pegs_it_left_turned():
    events = [lift(2, 1.0), turn(2, 1.5), lift(3, 2.0), turn(3, 2.5), lift(3, 3.0), turn(3, 3.5, "face A up"),
              lift(0, 4.0), turn(0, 4.5), lift(0, 5.0), turn(0, 5.5, "face A up"), lift(0, 6.0), turn(0, 6.5)]
    done = fdt.tally(events, {0: "face A up", 2: "face A up", 3: "face A up"}, 4)
    assert done.order == [2, 0] and done.turned_at[0] is events[-1] and done.turned_at[2].evidence["order"] == 1
    # Place 3 was turned back; place 1 could never be read, so it is not known to be turned.
    assert (done.turned_back, done.waiting, done.done_before) == ([3], [1, 3], [])
    nothing = fdt.tally([lift(1, 1.0), replace(1, 2.0)], ALL_A, 4)
    assert (nothing.turned_at, nothing.waiting) == ({}, [0, 1, 2, 3])


def test_the_tally_counts_within_the_start_and_end_the_clinician_entered():
    events = [e for k, site in enumerate((2, 3, 1, 0)) for e in (lift(site, 1.0 + k), turn(site, 1.5 + k))]
    whole = fdt.tally(events, ALL_A, 4)
    assert (whole.order, whole.before_start, whole.after_end, whole.turns) == ([2, 3, 1, 0], [], [], 4)
    assert all(whole.taken_up[site] is events[events.index(turn_) - 1] for site, turn_ in whole.turned_at.items())
    # A turn over before the start: its peg showed the turned face when the trial began. One after the end: its peg is left unturned.
    part = fdt.tally(events, ALL_A, 4, said=(2.0, 4.0))
    assert (part.order, part.done_before, part.waiting) == ([3, 1], [2], [0])
    assert (part.before_start, part.after_end, part.turns) == ([2], [0], 2)
    assert [e.evidence.get("order") for e in events if e.kind == "turn"] == [None, 1, 2, None]
    # A turn whose span holds the start or the end may have happened within them, and counts.
    hidden = [lift(2, 1.0), Event("turn", 2.0, 1.2, 2.0, site=2, evidence={"after": "face B up"}),
              lift(3, 3.0), Event("turn", 4.0, 3.2, 4.0, site=3, evidence={"after": "face B up"})]
    assert fdt.tally(hidden, ALL_A, 4, said=(1.9, 3.5)).order == [2, 3]
    assert fdt.tally(hidden, ALL_A, 4, said=(2.1, 3.1)).order == []
    # A peg turned before the start and turned back within the trial is not left turned by it.
    undone = events + [lift(2, 5.0), turn(2, 5.5, "face A up")]
    back = fdt.tally(undone, ALL_A, 4, said=(2.0, None))
    assert (back.order, back.turned_back, back.done_before) == ([3, 1, 0], [2], [])


def test_which_attempt_is_reported():
    first = [lift(0, 10.0), turn(0, 11.0), lift(1, 12.0), turn(1, 13.0)]
    second = [lift(0, 20.0), turn(0, 21.0, "face A up"), lift(1, 22.0), turn(1, 23.0, "face A up")]
    after = [lift(1, 30.0), replace(1, 31.0)]
    showing = {0: "face A up", 1: "face A up"}
    attempts = [first, second, after]
    tallies = [fdt.tally(first, showing, 2), fdt.tally(second, {0: "face B up", 1: "face B up"}, 2), fdt.tally(after, showing, 2)]
    # Left to itself: the last attempt that left a peg turned, not the peg handled after it.
    assert fdt.scored_attempt(attempts, tallies, None, None) == 1
    assert fdt.scored_attempt([after], tallies[2:], None, None) == 0
    # An end entered by the clinician: the attempt under way then, or the one before if it falls between two.
    assert [fdt.scored_attempt(attempts, tallies, None, end) for end in (5.0, 12.5, 16.0, 22.5, 40.0)] == [0, 0, 0, 1, 2]
    # A start alone: the first attempt still going on after it.
    assert [fdt.scored_attempt(attempts, tallies, start, None) for start in (5.0, 12.5, 16.0, 22.5, 40.0)] == [0, 0, 1, 1, 2]
    # Both: the end decides.
    assert fdt.scored_attempt(attempts, tallies, 9.0, 13.5) == 0
    # An attempt that has only taken up its first peg is not yet the one an end points at.
    assert [fdt.scored_attempt(attempts, tallies, None, end) for end in (20.5, 21.0)] == [0, 1]


def test_the_end_of_a_reported_attempt_points_at_that_attempt():
    # The last return of the first pass is seen late, after the first peg of the next has been lifted.
    events = [lift(0, 1.0), turn(0, 1.5), lift(1, 2.0), turn(1, 2.5), lift(2, 3.0), turn(2, 3.5), lift(3, 4.0),
              lift(0, 4.8), turn(3, 4.9004), turn(0, 5.5, "face A up")]
    attempts = fdt.split_attempts(events, ALL_A)
    tallies = [fdt.tally(attempts[0], ALL_A, 4), fdt.tally(attempts[1], {site: "face B up" for site in range(4)}, 4)]
    # Handed back as reported, to the millisecond, the end of the first attempt chooses the first attempt.
    assert fdt.scored_attempt(attempts, tallies, 0.5, 4.9) == 0
    assert fdt.tally(attempts[0], ALL_A, 4, said=(0.5, 4.9)).order == [0, 1, 2, 3]
    assert fdt.scored_attempt(attempts, tallies, 4.8, 5.5) == 1


def two_passes(pause=3.0, rest_between=True, duration=20.0, review=None, second=(2, 3, 1, 0)):
    """A practice run and then the test on a 2 x 2 board: every peg turned, then turned again."""
    board, time = apparatus(), timeline(duration)
    practice = handling((2, 3, 1, 0))
    test = handling(second, first_arrival=practice[0][3] + pause)
    view = readings(time, 4, practice, (test, FACE_A))
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, board["sites"], practice, test, rest_between=rest_between)])
    return interpret(time, view, skeleton, review=review), practice, test


def test_a_practice_run_and_the_test_are_two_attempts_and_the_test_is_scored():
    result, practice, test = two_passes()
    assert [(a["status"], a["progress"]) for a in result.attempts] == [("completed", "4 of 4 pegs turned")] * 2
    assert result.attempts[0]["end"] == pytest.approx(practice[0][3], abs=STEP)
    trial = result.trial
    assert (trial.status, trial.progress) == ("completed", "4 of 4 pegs turned")
    # Timed from the reach for the test's first peg, half a second before the hand is at it.
    assert trial.start == pytest.approx(test[2][0] - 0.5, abs=0.06) and trial.end == pytest.approx(test[0][3], abs=STEP)
    assert result.attempts[1] == {"start": trial.start, "end": trial.end, "status": "completed", "progress": "4 of 4 pegs turned", "by": "patient"}
    assert result.outcome.value == pytest.approx(trial.end - trial.start, abs=0.01)
    assert result.counts["pegs_turned"].value == 4.0 and result.apparatus["turn_order"] == [2, 3, 1, 0]
    # That the recording holds another attempt cannot change the score: a remark, not a note.
    assert "The recording holds 2 attempts at the test; attempt 2 is the one reported." in result.remarks
    assert not any("more than once" in text or "turned back" in text or "attempts" in text for text in result.notes + result.remarks[1:])
    # Every lasting turn carries its place in the order of its own attempt.
    assert [e.evidence["order"] for e in result.events if e.kind == "turn"] == [1, 2, 3, 4, 1, 2, 3, 4]


def test_a_hand_that_goes_straight_on_to_the_next_attempt_starts_it_where_the_last_one_ended():
    result, practice, test = two_passes(pause=0.3, rest_between=False)
    assert len(result.attempts) == 2 and "went straight on" in result.trial.start_rule
    # Where the practice ended: when its last peg was seen back. The first lift of the test is the latest it can have begun.
    assert result.trial.start == result.attempts[0]["end"] == pytest.approx(practice[0][3], abs=STEP)
    assert result.trial.start_span[1] == pytest.approx(test[2][1], abs=0.04)
    assert "went straight on" in result.outcome.reasons[0]
    assert any("stayed at the board for 0.6 s before it lifted the first peg" in reason for reason in result.outcome.reasons)


def test_a_hand_lost_from_sight_between_two_attempts_is_not_said_to_have_gone_straight_on():
    board, time = apparatus(), timeline(20.0)
    practice = handling((2, 3, 1, 0))
    test = handling((2, 3, 1, 0), first_arrival=practice[0][3] + 3.0)
    hand_ = working_hand(time, board["sites"], practice, test)
    seen_again = test[2][0] - 0.2
    hidden = (time > practice[0][3] + 0.6) & (time < seen_again)
    hand_.xyz[hidden], hand_.state[hidden] = np.nan, MISSING
    result = interpret(time, readings(time, 4, practice, (test, FACE_A)), Skeleton3D(time=time, hands=[hand_]))
    assert len(result.attempts) == 2 and "first tracked" in result.trial.start_rule
    assert result.trial.start == pytest.approx(seen_again, abs=STEP)


def test_the_clinician_can_have_the_other_attempt_reported():
    practice_over = handling((2, 3, 1, 0))[0][3]
    result, practice, test = two_passes(review={"trial_end_s": practice_over + 1.0})
    assert result.trial.end_source == "clinician" and result.trial.start == pytest.approx(practice[2][0] - 0.5, abs=0.06)
    assert "The recording holds 2 attempts at the test; attempt 1 is the one reported." in result.remarks
    # The other attempt keeps the times the detector gave it.
    assert result.attempts[1]["end"] == pytest.approx(test[0][3], abs=STEP)
    # An end moved within the test leaves the test the one reported.
    result, _, test = two_passes(review={"trial_end_s": test[0][3] - 0.5})
    assert "attempt 2 is the one reported" in result.remarks[-1] and result.trial.start == pytest.approx(test[2][0] - 0.5, abs=0.06)


def test_turns_undone_before_the_test_are_an_attempt_of_their_own():
    board, time = apparatus(), timeline(16.0)
    shown = handling((2,), first_arrival=1.0)
    undone = handling((2,), first_arrival=shown[2][3] + 0.5)
    plan = handling((2, 3, 1, 0), first_arrival=undone[2][3] + 2.0)
    view = readings(time, 4, shown, (undone, FACE_A), plan)
    result = interpret(time, view, Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan)]))
    assert [(a["status"], a["progress"]) for a in result.attempts] == [("stopped early", "0 of 4 pegs turned (1 turned and turned back)"),
                                                                       ("completed", "4 of 4 pegs turned")]
    assert result.trial.status == "completed" and result.counts["pegs_turned"].value == 4.0
    # Timed from the reach for the first peg of the test, not from the demonstration.
    assert result.trial.start == pytest.approx(plan[2][0] - 0.5, abs=0.06)
    assert any("2 attempts" in remark and "attempt 2" in remark for remark in result.remarks)


def seen_by_one_camera(*hands):
    """The hands as one camera alone reports them: its depth sensor gives no size to go by."""
    for track in hands:
        track.state[track.state != MISSING], track.size_m, track.size_samples = ONE_VIEW, np.nan, 0
    return list(hands)


@pytest.mark.parametrize("cameras", [2, 1])
def test_a_demonstration_by_an_adult_s_hand_is_the_examiner_s_where_two_cameras_measured_the_hands(cameras):
    # An adult turns peg 3 and turns it back to show how, then a 4-year-old does the test.
    board, time = apparatus(), timeline(16.0)
    shown = handling((2,), first_arrival=1.0)
    undone = handling((2,), first_arrival=shown[2][3] + 0.5)
    plan = handling((2, 3, 1, 0), first_arrival=undone[2][3] + 2.0)
    examiner = working_hand(time, board["sites"], shown, undone, span=ADULT_SPAN)
    gone = time > undone[2][3] + 0.5
    examiner.xyz[gone], examiner.state[gone] = np.nan, MISSING
    child = working_hand(time, board["sites"], plan, span=CHILD_SPAN)
    hands = [child, examiner] if cameras == 2 else seen_by_one_camera(child, examiner)
    result = interpret(time, readings(time, 4, shown, (undone, FACE_A), plan), Skeleton3D(time=time, hands=hands, hand_size_m=CHILD_SPAN),
                       cameras=cameras)
    assert result.trial.status == "completed" and result.counts["pegs_turned"].value == 4.0 and result.working_hand_index == 0
    shown_how = [e for e in result.events if e.time < plan[2][0]]
    if cameras == 2:
        assert [a["by"] for a in result.attempts] == ["another person", "patient"]
        assert all(e.evidence["why_not_counted"] == BY_ANOTHER_PERSON for e in shown_how) and len(shown_how) == 4
        assert result.attempts[0]["progress"] == "0 of 4 pegs turned"
    else:
        # One camera cannot show whose hand it was: the demonstration is an attempt like any other.
        assert [a["by"] for a in result.attempts] == ["unknown", "unknown"]
        assert all(e.evidence["why_not_counted"] == BEFORE_START for e in shown_how)
    assert not any("another person" in note for note in result.notes)


def test_the_patient_s_hand_is_the_one_that_did_the_attempt_reported_even_where_the_examiner_s_did_more():
    # The adult turns all four pegs and back to show how; the child then turns one peg before the recording ends.
    board, time = apparatus(), timeline(20.0)
    shown = handling((2, 3, 1, 0), first_arrival=1.0)
    undone = handling((2, 3, 1, 0), first_arrival=shown[0][3] + 0.5)
    tried = handling((2,), first_arrival=undone[0][3] + 2.0)
    examiner = working_hand(time, board["sites"], shown, undone, span=ADULT_SPAN)
    gone = time > undone[0][3] + 0.5
    examiner.xyz[gone], examiner.state[gone] = np.nan, MISSING
    child = working_hand(time, board["sites"], tried, span=CHILD_SPAN)
    result = interpret(time, readings(time, 4, shown, (undone, FACE_A), tried), Skeleton3D(time=time, hands=[examiner, child]))
    assert [a["by"] for a in result.attempts] == ["another person", "another person", "patient"]
    assert result.working_hand_index == 1 and result.counts["pegs_turned"].value == 1.0
    # The patient's hand so taken is the smaller of the two: nothing to ask.
    assert result.checks == []


WHO = "Two people's hands worked at the board; the larger was taken as the patient's."


@pytest.mark.parametrize("sizes", ["adult and child", "not measured", "child alone"])
def test_an_adult_s_demonstration_after_the_child_s_try_is_for_the_clinician_to_check(sizes):
    # The child turns peg 3 and turns it back; then an adult turns all four to show how, and the recording ends. The
    # adult's run is the one reported. Where two cameras measured the two hands, the larger was taken for the patient's
    # while the smaller also worked at the board: who did the test is asked, and the time is an estimate. One camera
    # measures no size, and nothing is said; nor is anything where one hand did it all.
    board, time = apparatus(), timeline(20.0)
    tried = handling((2,), first_arrival=1.0)
    undone = handling((2,), first_arrival=tried[2][3] + 0.5)
    shown = handling((2, 3, 1, 0), first_arrival=undone[2][3] + 3.0)
    if sizes == "child alone":
        hands = [working_hand(time, board["sites"], tried, undone, shown, span=CHILD_SPAN)]
    else:
        child = working_hand(time, board["sites"], tried, undone, span=CHILD_SPAN)
        gone = time > undone[2][3] + 0.5
        child.xyz[gone], child.state[gone] = np.nan, MISSING
        adult = working_hand(time, board["sites"], shown, span=ADULT_SPAN)
        adult.xyz[~gone], adult.state[~gone] = np.nan, MISSING
        hands = [child, adult] if sizes == "adult and child" else seen_by_one_camera(child, adult)
    view, skeleton, cameras = (readings(time, 4, tried, (undone, FACE_A), shown), Skeleton3D(time=time, hands=hands, hand_size_m=CHILD_SPAN),
                               1 if sizes == "not measured" else 2)
    result = interpret(time, view, skeleton, cameras=cameras)
    assert result.trial.status == "completed" and result.counts["pegs_turned"].value == 4.0 and result.trial.start > undone[2][3]
    asked = sizes == "adult and child"
    assert result.checks == ([f"{WHO} Please check who did the test."] if asked else [])
    assert result.outcome.status == ESTIMATED and (WHO in result.outcome.reasons) == asked
    # Every value of the attempt reported says the same: the pegs turned, and the total with penalties and the rate,
    # which go by the time. The number of peg places is the board's.
    for key in ("pegs_turned", "total_with_penalties_s", "pegs_per_second"):
        value = result.counts[key]
        assert (WHO in value.reasons) == asked and value.reasons.count(WHO) == asked and (value.status != MEASURED or not asked)
    assert result.counts["peg_places"].reasons == []
    # So do the pegs turned by a time limit that the run went past.
    within = interpret(time, view, skeleton, cameras=cameras, limit=3.0).counts["pegs_turned_in_time_limit"]
    assert within.value == 1.0 and (WHO in within.reasons) == asked and (within.status != MEASURED or not asked)


@pytest.mark.parametrize("examiner_span, cameras, measured_at, by_examiner", [
    (ADULT_SPAN, 2, None, True), (ADULT_SPAN, 1, None, False), (0.8 * ADULT_SPAN, 2, None, False), (ADULT_SPAN, 2, SIZE_SAMPLES - 1, False)],
    ids=["adult, two cameras", "adult, one camera", "of about the child's size", "adult, measured too briefly"])
def test_a_peg_turned_by_another_person_s_hand_in_the_test_is_not_counted_and_said(examiner_span, cameras, measured_at, by_examiner):
    # A child whose right hand spans seven tenths of an adult's turns three pegs; another hand, a left one, turns the
    # fourth. Two cameras recognize an adult's hand by its size, but not a hand within a third of the child's size, nor one
    # whose size they measured at too few instants to go by.
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    child = working_hand(time, board["sites"], {site: plan[site] for site in (2, 3, 1)}, span=0.7 * ADULT_SPAN)
    other = working_hand(time, board["sites"], {0: plan[0]}, span=examiner_span, side="left")
    other.size_samples = measured_at or other.size_samples
    hands = [child, other] if cameras == 2 else seen_by_one_camera(child, other)
    result = interpret(time, readings(time, 4, plan), Skeleton3D(time=time, hands=hands, hand_size_m=0.7 * ADULT_SPAN), cameras=cameras)
    last = [e for e in result.events if e.site == 0]
    assert result.attempts[0]["by"] == ("patient" if cameras == 2 else "unknown")
    # Only a hand that may be the patient's makes the patient's hands two.
    assert any("Please check whether both hands were used" in check for check in result.checks) == (not by_examiner)
    if by_examiner:
        assert all(not e.evidence["counted"] and e.evidence["why_not_counted"] == BY_ANOTHER_PERSON and "order" not in e.evidence for e in last)
        assert result.counts["pegs_turned"].value == 3.0 and result.outcome.value is None and result.trial.status == "stopped early"
        assert ("Turned by another person's hand, plainly larger or smaller than the hand that did the test, and so not counted as turned: "
                "place 1.") in result.notes
        # The score says why it has no time, and the note which peg another person's hand turned.
        assert result.outcome.reasons == ["Only 3 of 4 pegs were turned by the hand that did the test, so there is no time for the whole board."]
    else:
        assert all(e.evidence.get("counted", True) for e in last) and result.counts["pegs_turned"].value == 4.0
        assert result.trial.status == "completed" and not any("another person" in note for note in result.notes)


def test_a_finger_pointing_at_the_peg_the_child_turns_does_not_make_the_turn_another_person_s():
    # An adult's fingertip comes down to 5 mm over peg 2, nearer to its top than the child's gripping fingers, while
    # the child turns it.
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    child = working_hand(time, board["sites"], plan, span=CHILD_SPAN)
    arrive, _, _, leave = plan[1]
    away, over = REST + [0.0, 0.5, 0.0], np.asarray(board["sites"][1]) + [0.0, 0.0, 0.005] - JOINTS[8] * ADULT_SPAN / SPAN
    pointing = hand(time, [(0.0, away), (arrive - 0.6, away), (arrive - 0.1, over), (leave + 0.1, over), (leave + 0.6, away), (11.0, away)],
                    side="left", span=ADULT_SPAN)
    result = interpret(time, readings(time, 4, plan), Skeleton3D(time=time, hands=[child, pointing], hand_size_m=CHILD_SPAN))
    assert all(e.evidence.get("counted", True) for e in result.events) and result.trial.status == "completed"
    assert not any("another person" in note for note in result.notes)


def test_a_peg_turned_while_the_child_s_hand_was_not_tracked_is_the_child_s():
    # An adult's hand rests on the board 4 cm from peg 1 all through the test, and the child's hand is not tracked
    # while it turns that peg. The adult's is the only hand seen at the peg, but nothing shows that the child's was
    # elsewhere: the turn counts.
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    child = working_hand(time, board["sites"], plan, span=CHILD_SPAN)
    arrive, _, _, leave = plan[0]
    lost = (time > arrive - 0.3) & (time < leave + 0.3)
    child.xyz[lost], child.state[lost] = np.nan, MISSING
    beside = np.asarray(board["sites"][0]) + [-0.04, 0.0, 0.0]
    adult = hand(time, [(0.0, beside), (11.0, beside)], side="left", span=ADULT_SPAN)
    result = interpret(time, readings(time, 4, plan), Skeleton3D(time=time, hands=[child, adult], hand_size_m=CHILD_SPAN))
    assert [e.evidence.get("counted", True) for e in result.events if e.site == 0] == [True, True]
    assert result.trial.status == "completed" and result.outcome.value is not None
    assert not any("another person" in note for note in result.notes)


def test_a_lift_whose_peg_another_person_put_back_says_so():
    # The child turns peg 2, then takes up peg 1 and drops it out of reach; the adult puts it back turned.
    board, time = apparatus(), timeline(10.0)
    first, dropped = handling((1,)), handling((0,), first_arrival=4.0, out=2.0)
    child = working_hand(time, board["sites"], first, {0: (4.0, 4.3, 4.6, 4.6)}, span=CHILD_SPAN)
    _, _, back, leave = dropped[0]
    peg, away = np.asarray(board["sites"][0]), REST + [0.0, 0.5, 0.0]
    adult = hand(time, [(0.0, away), (back - 0.5, away), (back, peg), (leave, peg), (leave + 0.5, away), (11.0, away)], span=ADULT_SPAN)
    result = interpret(time, readings(time, 4, first, dropped), Skeleton3D(time=time, hands=[child, adult], hand_size_m=CHILD_SPAN))
    assert [(e.kind, e.site, e.evidence.get("why_not_counted")) for e in result.events] == [
        ("lift", 1, None), ("turn", 1, None), ("lift", 0, BY_ANOTHER_PERSON), ("turn", 0, BY_ANOTHER_PERSON)]
    assert result.working_hand_index == 0 and result.counts["pegs_turned"].value == 1.0


def test_a_peg_the_child_turned_again_after_another_person_turned_it_back_counts_and_is_not_said_otherwise():
    # The child turns pegs 3 and 4; the adult turns 4 back; the child turns it again and goes on.
    board, time = apparatus(), timeline(16.0)
    first = handling((2, 3))
    undone = handling((3,), first_arrival=first[3][3] + 1.0)
    rest = handling((3, 1, 0), first_arrival=undone[3][3] + 1.0)
    child = working_hand(time, board["sites"], first, rest, span=CHILD_SPAN)
    adult = working_hand(time, board["sites"], undone, span=ADULT_SPAN)
    gone = (time < undone[3][0] - 0.5) | (time > undone[3][3] + 0.5)
    adult.xyz[gone], adult.state[gone] = np.nan, MISSING
    result = interpret(time, readings(time, 4, first, (undone, FACE_A), rest), Skeleton3D(time=time, hands=[child, adult], hand_size_m=CHILD_SPAN))
    turned_back = [e for e in result.events if e.site == 3 and undone[3][0] < e.time < undone[3][3] + 0.1]
    assert [e.evidence["why_not_counted"] for e in turned_back] == [BY_ANOTHER_PERSON] * 2
    assert result.trial.status == "completed" and result.counts["pegs_turned"].value == 4.0
    assert not any("another person" in note for note in result.notes)


def test_a_peg_handled_after_the_test_does_not_take_its_place():
    board, time = apparatus(), timeline(16.0)
    plan = handling((2, 3, 1, 0))
    again = handling((1,), first_arrival=plan[0][3] + 2.0)
    back = handling((1,), first_arrival=again[1][3] + 0.5)
    view = readings(time, 4, plan, (again, FACE_A), back)
    result = interpret(time, view, Skeleton3D(time=time, hands=[working_hand(time, board["sites"], plan)]))
    assert [a["progress"] for a in result.attempts] == ["4 of 4 pegs turned", "0 of 4 pegs turned (1 turned and turned back)"]
    assert result.trial.status == "completed" and result.trial.end == pytest.approx(plan[0][3], abs=STEP)
    assert "The recording holds 2 attempts at the test; attempt 1 is the one reported." in result.remarks
    assert [e.evidence.get("why_not_counted") for e in result.events if e.site == 1] == [None] * 2 + [AFTER_END] * 4


def test_a_peg_turned_twice_within_the_test_is_said():
    board, time = apparatus(), timeline(20.0)
    plan = handling((2, 3, 1, 0), pause=3.0)
    # The second peg is turned back straight after its turn, and then turned once more.
    slip = handling((3,), first_arrival=plan[3][3] + 0.3)
    again = handling((3,), first_arrival=slip[3][3] + 0.3)
    result = interpret(time, readings(time, 4, plan, (slip, FACE_A), again), Skeleton3D(time=time, hands=[]))
    assert len(result.attempts) == 1 and result.trial.status == "completed"
    # The score counts the peg once, by its last turn: a remark.
    assert "Some pegs were turned more than once in this attempt." in result.remarks
    assert not any("more than once" in note for note in result.notes)
    # If it is left turned back instead, the peg does not count and the test is not complete. That is a note, because it affects the score.
    result = interpret(time, readings(time, 4, plan, (slip, FACE_A)), Skeleton3D(time=time, hands=[]))
    assert result.trial.progress == "3 of 4 pegs turned (1 turned and turned back)" and result.trial.status == "stopped early"
    assert "Turned and then turned back, and so not counted as turned: place 4." in result.notes


def uncounted(result):
    return [(e.kind, e.site) for e in result.events if e.evidence.get("counted", True) is False]


def test_events_that_are_no_item_of_the_score_say_so_and_the_time_per_peg_leaves_them_out():
    # A test read in full: every event is an item of the score, and none needs to say so.
    result, _ = run()
    assert not any("counted" in e.evidence for e in result.events)
    # A practice run before the test: listed, not counted.
    result, practice, test = two_passes()
    assert uncounted(result) == [(kind, site) for site in (2, 3, 1, 0) for kind in ("lift", "turn")]
    assert all("counted" not in e.evidence for e in result.events if e.time >= result.trial.start)
    # Each says why, apart from its remarks.
    assert {e.evidence["why_not_counted"] for e in result.events if "counted" in e.evidence} == {BEFORE_START}
    assert not any(BEFORE_START in e.flags for e in result.events)
    # A peg put back with the same face up, and the lift before it.
    board, time = apparatus(), timeline(12.0)
    plan = handling((2, 3, 1, 0))
    again = handling((2,), first_arrival=plan[0][3] + 0.3)
    result = interpret(time, readings(time, 4, ({2: plan[2]}, FACE_A), {site: plan[site] for site in (3, 1, 0)}, again), Skeleton3D(time=time, hands=[]))
    assert uncounted(result) == [("lift", 2), ("replace", 2)]
    assert [e.evidence["why_not_counted"] for e in result.events if "counted" in e.evidence] == [fdt.REPLACED] * 2
    # A peg turned, turned back and turned again within the test: only its last turn, and the lift that began it, count.
    time = timeline(20.0)
    plan = handling((2, 3, 1, 0), pause=3.0)
    slip = handling((3,), first_arrival=plan[3][3] + 0.3)
    again = handling((3,), first_arrival=slip[3][3] + 0.3)
    result = interpret(time, readings(time, 4, plan, (slip, FACE_A), again), Skeleton3D(time=time, hands=[]))
    assert uncounted(result) == [("lift", 3), ("turn", 3), ("lift", 3), ("turn", 3)]
    last_lift, last_turn = [e for e in result.events if e.site == 3][-2:]
    assert "counted" not in last_lift.evidence and "counted" not in last_turn.evidence
    assert [e.evidence["why_not_counted"] for e in result.events if "counted" in e.evidence] == [fdt.TURNED_AGAIN] * 4
    # Turned back and left so: none of its turns counts, the first no more than the last.
    left_back = interpret(time, readings(time, 4, plan, (slip, FACE_A)), Skeleton3D(time=time, hands=[]))
    assert [e.evidence["why_not_counted"] for e in left_back.events if e.site == 3] == [fdt.NOT_LEFT_TURNED] * 4
    # Showing the turned face when the test began, turned away and back: it had been turned before, by every one of its turns.
    first = handling((2,))
    away = handling((3,), first_arrival=first[2][3] + 0.3)
    back = handling((3,), first_arrival=away[3][3] + 0.3)
    view = readings(time, 4, first, (away, FACE_A), back, handling((1, 0), first_arrival=back[3][3] + 0.3))
    view[time < away[3][0], 3] = FACE_B
    turned_before = interpret(time, view, Skeleton3D(time=time, hands=[]))
    assert len(turned_before.attempts) == 1 and turned_before.apparatus["turn_order"] == [2, 1, 0]
    assert [e.evidence["why_not_counted"] for e in turned_before.events if e.site == 3] == [fdt.TURNED_ALREADY] * 4
    # The time per peg is measured between the turns that count, though the others lie within the trial.
    cycle, varying = measures.cycle_times(result.to_dict(), result.trial.start, result.trial.end)[0]
    assert (cycle.key, cycle.n) == ("cycle_time_turn", 3) and (varying.key, varying.n) == ("cycle_time_cv_turn", 3)
    # Turns outside the start and end the clinician set.
    plan = handling((2, 3, 1, 0))
    result, _ = run(review={"trial_start_s": plan[2][3] + 0.1, "trial_end_s": plan[1][3] + 0.1})
    assert uncounted(result) == [("lift", 2), ("turn", 2), ("lift", 0), ("turn", 0)]
    assert [e.evidence["why_not_counted"] for e in result.events if "counted" in e.evidence] == [BEFORE_START] * 2 + [AFTER_END] * 2
    # An end set while the last peg was seen out of its hole: it was taken up before the end and came back after it.
    result, _ = run(review={"trial_end_s": plan[0][1] + 0.3})
    lift, back = [e for e in result.events if e.site == 0]
    assert lift.time < result.trial.end < back.earliest
    assert (lift.evidence["why_not_counted"], back.evidence["why_not_counted"]) == (fdt.BACK_AFTER_END, AFTER_END)


def test_a_test_that_runs_past_two_minutes_is_noted_with_the_pegs_turned_by_then():
    plan = handling((2, 3, 1, 0), first_arrival=5.0, pause=42.0)
    result, _ = run(duration=140.0, plan=plan)
    assert result.trial.status == "completed" and result.outcome.value > fdt.TIME_LIMIT_S
    assert result.counts["pegs_turned_in_time_limit"].value == 3.0
    assert any("ran past 120 s" in remark and "3 pegs" in remark for remark in result.remarks)
    assert "pegs_turned_in_time_limit" not in run()[0].counts
    # The pegs turned by then are as far to be trusted as the pegs turned, and for the same reasons.
    alone, _ = run(duration=140.0, plan=plan, cameras=1)
    in_time = alone.counts["pegs_turned_in_time_limit"]
    assert (in_time.value, in_time.status, in_time.reasons) == (3.0, ESTIMATED, [fdt.ONE_CAMERA])
    # A test given up after two pegs did not run on, however long the recording does.
    result, _ = run(order=(2, 3), duration=140.0)
    assert result.trial.status == "stopped early" and "pegs_turned_in_time_limit" not in result.counts
    # One that the recording cut short while a peg was out may have.
    board, time = apparatus(), timeline(140.0)
    view = readings(time, 4, handling((2, 3)), {1: (10.0, 10.3, 500.0, 500.2)})
    result = interpret(time, view, Skeleton3D(time=time, hands=[]))
    assert result.trial.status == "recording ended" and result.counts["pegs_turned_in_time_limit"].value == 2.0
    (out,) = [e for e in result.events if e.site == 1]
    assert out.kind == "lift" and out.evidence["why_not_counted"] == fdt.NOT_BACK
    # Taken up after the end the clinician set, it is one more event after the end.
    result = interpret(time, view, Skeleton3D(time=time, hands=[]), review={"trial_end_s": 9.5})
    (out,) = [e for e in result.events if e.site == 1]
    assert out.evidence["why_not_counted"] == AFTER_END


def test_a_pushed_board_is_noted_and_the_hand_is_looked_for_at_the_new_place():
    board, time = apparatus(), timeline(10.0)
    plan = handling((2, 3, 1, 0))
    pushed_at = plan[3][3] + 0.1
    place = np.array([0.012, 0.016, np.radians(4.0)])
    later = fdt.pushed(np.asarray(board["sites"]), place)
    sites_then = [board["sites"][s] if plan[s][0] < pushed_at else later[s] for s in range(4)]
    skeleton = Skeleton3D(time=time, hands=[working_hand(time, sites_then, plan)])
    stayed = [{"from_s": 0.0, "to_s": pushed_at, "shift_m": [0.0, 0.0], "turn_rad": 0.0},
              {"from_s": pushed_at, "to_s": 10.0, "shift_m": place[:2].tolist(), "turn_rad": float(place[2])}]
    result = interpret(time, readings(time, 4, plan), skeleton, stayed=stayed)
    assert any(f"pushed at about {pushed_at:.1f} s, by about 20 mm and 4 degrees" in note for note in result.notes)
    assert not any("could not be made out" in note for note in result.notes)
    assert all(e.evidence["hand_gap_mm"] <= 15 for e in result.events)
    assert all(e.evidence["timed_by"] == "fingers starting to rise from the peg" for e in result.events if e.kind == "lift")
    assert result.apparatus["placements"] == stayed


def test_time_during_which_the_board_could_not_be_found_is_said():
    board, time = apparatus(), timeline(12.0)
    plan = handling((2, 3, 1, 0))
    view = readings(time, 4, plan)
    lost = (time > 5.0) & (time < 8.0)
    view[lost] = UNKNOWN
    stayed = [{"from_s": 0.0, "to_s": 5.0, "shift_m": [0.0, 0.0], "turn_rad": 0.0}, {"from_s": 8.0, "to_s": 12.0, "shift_m": [0.0, 0.0], "turn_rad": 0.0}]
    result = interpret(time, view, Skeleton3D(time=time, hands=[]), stayed=stayed)
    assert "For about 3 s in all the board could not be made out where it had stood or been pushed to; no peg was read then." in result.notes
    assert not any("The board was pushed" in note for note in result.notes)
    # Never found at all: nothing is read, and that is the one thing said about the pegs.
    result = interpret(time, np.full_like(view, UNKNOWN), Skeleton3D(time=time, hands=[]), stayed=[])
    assert result.trial.status == "not found" and any("For about 12 s" in note for note in result.notes)
    assert not any("clear view" in note for note in result.notes)


def test_a_last_peg_hidden_for_long_makes_the_end_an_estimate_with_its_width():
    plan = handling((2, 3, 1, 0), release=1.5)
    result, _ = run(duration=16.0, plan=plan)
    hidden = [reason for reason in result.outcome.reasons if "hidden for" in reason]
    assert len(hidden) == 1 and "1.6 s" in hidden[0]
    assert result.trial.end_span[1] - result.trial.end_span[0] == pytest.approx(1.6, abs=0.07)
