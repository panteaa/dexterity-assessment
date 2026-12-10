"""The Nine-Hole Peg Test reader, on made-up inputs for which the answer is known.

Nothing here reads a recording. The board finder gets point sets, height maps
and flattened views drawn from a known board. The hole reader gets depth
readings laid out by hand. The part that turns readings into events, attempts,
a trial and a score gets scripted readings together with a scripted hand.
"""

from dataclasses import replace
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from ue_assess.model import CONFIRMED, ESTIMATED, INFERRED, MEASURED, SINGLE, UNAVAILABLE, UNRELIABLE, Event, Trial
from ue_assess.pose.fuse import ONE_VIEW, TWO_VIEWS, Hand3D, Skeleton3D
from ue_assess.tasks import BY_ANOTHER_PERSON, nhpt
from ue_assess.tasks.nhpt import _EMPTY, _FILLED, _HELD, _UNKNOWN, Board, DepthView, Observation, Pose, Reach, View

PITCH, RADIUS, TOP = 0.044, 0.0055, 0.025  # a board much like the demo's: hole spacing, hole radius, height of the top (m)
STEP = nhpt.READ_STEP_S


def lattice(angle_deg=0.0, center=(0.0, 0.0), pitch=PITCH, size=3):
    """Hole centers of a square grid, row-major, turned about its middle."""
    a = np.radians(angle_deg)
    u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    middle = (size - 1) / 2.0
    return np.array([np.asarray(center) + pitch * ((i - middle) * u + (j - middle) * v) for i in range(size) for j in range(size)])


# ---------------------------------------------------------------------------------
# Finding the board
# ---------------------------------------------------------------------------------


def test_fit_grid_finds_the_nine_holes_among_other_spots():
    holes = lattice(angle_deg=27.0, center=(0.20, 0.15))
    clutter = np.array([[0.05, 0.05], [0.31, 0.02], [0.215, 0.171], [0.02, 0.28]])
    fit = nhpt.fit_grid(np.vstack([clutter, holes]))
    assert fit["seen"].all() and fit["extra"] == 0
    assert fit["pitch"] == pytest.approx(PITCH, abs=1e-6) and fit["rms"] < 1e-6
    assert np.linalg.norm(fit["grid"][:, None] - holes[None], axis=2).min(axis=1).max() < 1e-6


def test_fit_grid_places_the_holes_it_cannot_see():
    holes = lattice(angle_deg=-12.0, center=(0.1, 0.1))
    hidden = [0, 4, 8]  # a diagonal of pegs: every row and column still shows two holes
    rng = np.random.default_rng(1)
    seen = np.delete(holes, hidden, axis=0) + rng.normal(0.0, 0.0004, (6, 2))
    fit = nhpt.fit_grid(seen)
    assert fit["seen"].sum() == 6 and nhpt.spans_grid(fit["seen"])
    # The three plugged holes are where the lattice says they must be.
    assert np.linalg.norm(fit["grid"][:, None] - holes[None], axis=2).min(axis=1).max() < 0.0015


def test_fit_grid_reports_a_lattice_that_goes_on_beyond_three_by_three():
    assert nhpt.fit_grid(lattice(size=4))["extra"] >= 3


def test_fit_grid_needs_four_points_on_one_lattice():
    assert nhpt.fit_grid(lattice()[:3]) is None
    assert nhpt.fit_grid(np.zeros((0, 2))) is None
    # Spots too far apart or too close together to be neighboring holes.
    assert nhpt.fit_grid(lattice(pitch=0.10)) is None
    assert nhpt.fit_grid(lattice(pitch=0.008)) is None


def test_two_rows_do_not_say_where_the_third_is():
    two_rows = np.array([1, 1, 1, 1, 1, 1, 0, 0, 0], dtype=bool)
    assert not nhpt.spans_grid(two_rows) and not nhpt.spans_grid(two_rows.reshape(3, 3).T.reshape(-1))
    assert nhpt.spans_grid(np.eye(3, dtype=bool).reshape(-1))


def test_hole_numbers_do_not_depend_on_how_the_lattice_was_found():
    holes = lattice(angle_deg=20.0, center=(0.4, 0.05)).reshape(3, 3, 2)
    reference = holes.reshape(-1, 2)[nhpt.world_order(holes.reshape(-1, 2))]
    for turned in (holes, holes[::-1], holes[:, ::-1], holes.transpose(1, 0, 2), np.rot90(holes), np.rot90(holes, 2)):
        flat = turned.reshape(-1, 2)
        assert np.allclose(flat[nhpt.world_order(flat)], reference)
    # Rows run toward larger x, and within a row toward larger y.
    assert reference[0, 0] < reference[3, 0] < reference[6, 0] and reference[0, 1] < reference[1, 1]


def flat_view(holes_m, cell=nhpt.SEARCH_CELL_M, size_m=0.20, hole_radius=RADIUS, plugged=(), level=190):
    """A camera's flattened gray view of a pale board with dark holes, an engraved
    line and a dark hinge."""
    n = int(size_m / cell)
    view = np.full((n, n), level, dtype=np.uint8)
    cv2.line(view, (0, n // 3), (n - 1, n // 3 + 40), int(0.75 * level), max(1, int(0.002 / cell)))
    cv2.rectangle(view, (int(0.01 / cell), int(0.16 / cell)), (int(0.03 / cell), int(0.17 / cell)), 30, -1)
    for k, (x, y) in enumerate(holes_m):
        if k not in plugged:
            cv2.circle(view, (int(round(x / cell)), int(round(y / cell))), int(round(hole_radius / cell)), int(0.3 * level), -1, cv2.LINE_AA)
    return cv2.GaussianBlur(view, (0, 0), 0.0012 / cell)


def test_dark_spots_are_the_holes_and_not_the_hinge_or_the_engraving():
    holes = lattice(angle_deg=31.0, center=(0.10, 0.09))
    spots = nhpt.dark_spots(flat_view(holes), nhpt.SEARCH_CELL_M)
    assert len(spots) == 9
    # The engraved line runs through two of the holes and pulls their centers by a
    # millimeter; a quarter of a hole's radius is still well inside the hole.
    assert np.linalg.norm(spots[:, None, :2] - holes[None], axis=2).min(axis=0).max() < RADIUS / 4
    # The view is blurred over more than a millimeter; the holes still measure
    # what they are, to within a tenth.
    assert np.allclose(spots[:, 2], 2 * RADIUS, atol=0.001)
    fit = nhpt.fit_grid(spots[:, :2])
    assert fit["seen"].all() and fit["pitch"] == pytest.approx(PITCH, abs=0.0005)


def test_dark_spots_too_big_for_holes_are_ignored():
    # Tops of thick pegs, as on the board of another test: twice a hole's size.
    assert len(nhpt.dark_spots(flat_view(lattice(center=(0.10, 0.09)), hole_radius=0.011), nhpt.SEARCH_CELL_M)) == 0


def height_map(slab_m=0.025, cells=120):
    """A table with a slab on it, pegs standing in the slab, an arm across one
    corner and a low mat beside it."""
    rng = np.random.default_rng(0)
    heights = rng.normal(0.0, 0.002, (cells, cells)).astype(np.float32)
    heights[30:70, 20:80] = slab_m + rng.normal(0.0, 0.0015, (40, 60))
    heights[45:48, 40:43] = slab_m + 0.03  # a peg
    heights[55:58, 60:63] = slab_m + 0.03
    heights[30:40, 70:120] = 0.12  # the arm, lying over a corner of the slab
    heights[90:110, 20:80] = 0.006  # a mat, thinner than any board
    return heights


def test_flat_tops_finds_the_slab_and_its_height():
    tops = nhpt.flat_tops(height_map(), nhpt.MAP_CELL_M)
    assert len(tops) == 1
    level, mask = tops[0]
    assert level == pytest.approx(0.025, abs=0.001)
    assert mask[50, 30] and not mask[35, 75] and not mask[100, 50] and not mask[46, 41]


def test_a_slab_thinner_than_a_hole_is_deep_is_not_a_board():
    assert nhpt.flat_tops(height_map(slab_m=0.008), nhpt.MAP_CELL_M) == []


def test_footprint_closes_the_dents_left_by_pegs_and_arm():
    _, mask = nhpt.flat_tops(height_map(), nhpt.MAP_CELL_M)[0]
    outline = nhpt.footprint(mask)
    assert outline[:, 0].min() == pytest.approx(20, abs=1) and outline[:, 0].max() == pytest.approx(79, abs=1)
    assert outline[:, 1].min() == pytest.approx(30, abs=1) and outline[:, 1].max() == pytest.approx(69, abs=1)
    # The peg cells, missing from the top itself, lie inside the outline.
    assert cv2.pointPolygonTest(outline.reshape(-1, 1, 2).astype(np.float32), (41.0, 46.0), False) > 0


# ---------------------------------------------------------------------------------
# Reading a hole
# ---------------------------------------------------------------------------------


def reading_view(discs, level=200.0, cells=96, contrast=0.6):
    """A flattened view at reading resolution with dark discs at (column, row)."""
    yy, xx = np.mgrid[0:cells, 0:cells].astype(float)
    view = np.full((cells, cells), level)
    for col, row in discs:
        inside = np.clip(nhpt.CELLS_PER_RADIUS + 0.5 - np.hypot(xx - col, yy - row), 0.0, 1.0)  # soft edge
        view -= contrast * level * inside
    return view.astype(np.float32)


def test_a_hole_is_found_to_a_fraction_of_a_cell_and_whatever_the_exposure():
    bright = nhpt.round_peaks(nhpt.disc_response(reading_view([(40.3, 51.6)])), 0.1)
    dim = nhpt.round_peaks(nhpt.disc_response(reading_view([(40.3, 51.6)], level=80.0)), 0.1)
    assert len(bright) == len(dim) == 1
    assert bright[0, :2] == pytest.approx([40.3, 51.6], abs=0.25)
    assert bright[0, 2] == pytest.approx(0.6, abs=0.06) and dim[0, 2] == pytest.approx(bright[0, 2], abs=0.01)


def test_a_streak_is_not_a_hole():
    view = np.full((96, 96), 200.0, dtype=np.float32)
    view[46:50, 10:86] = 80.0  # the shaded side of a peg, an engraved line
    assert len(nhpt.round_peaks(nhpt.disc_response(view), 0.1)) == 0


def test_fit_pose_recovers_a_turn_and_a_shift():
    holes = lattice()
    moved = Pose(np.radians(7.0), (0.012, -0.004)).apply(holes)
    pose = nhpt.fit_pose(holes, moved)
    assert np.degrees(pose.angle) == pytest.approx(7.0, abs=1e-6) and pose.shift == pytest.approx((0.012, -0.004), abs=1e-9)


def seen(*which, ago=0.1):
    """Seconds since each hole was last seen in some state: ``ago`` for the holes
    named, never for the others."""
    since = np.full(9, np.inf)
    since[list(which)] = ago
    return since


def follow(pose, holes, discs, was_open=(), was_plugged=(), hidden=(), ago=0.1):
    """Follow the board when every hole but the ``hidden`` ones is in plain view,
    so that a hole in view without a disc is seen plugged."""
    def plugged(trial):
        on_disc = np.zeros(9, dtype=bool)
        for expected, shown in zip(holes, discs):
            if len(shown):
                on_disc |= (np.linalg.norm(shown[:, None] - trial.apply(expected)[None], axis=2) <= RADIUS).any(axis=0)
        on_disc[list(hidden)] = True
        return ~on_disc
    return nhpt.follow_board(pose, holes, discs, PITCH, RADIUS, seen(*was_open, ago=ago), seen(*was_plugged, ago=ago), plugged)


def hole_error(pose, true):
    """Largest distance between where two poses put a hole."""
    return np.linalg.norm(pose.apply(lattice()) - true.apply(lattice()), axis=1).max()


def test_the_board_is_followed_through_a_nudge_and_a_turn():
    holes = lattice()
    nudged = Pose(np.radians(4.0), (0.009, 0.005))
    pose, followed = follow(Pose(), [holes], [nudged.apply(holes)[[0, 2, 7]]], was_open=(0, 2, 7))
    assert followed and hole_error(pose, nudged) < 0.001


def test_the_pose_is_left_alone_while_the_discs_still_fit():
    holes = lattice()
    drifted = Pose(0.0, (0.001, 0.0)).apply(holes)[[0, 2, 7]]  # a millimeter: within the scatter of measured discs
    pose, followed = follow(Pose(), [holes], [drifted], was_open=(0, 2, 7))
    assert followed and pose == Pose()


def test_two_cameras_follow_the_board_together():
    holes = lattice()
    nudged = Pose(0.0, (0.010, 0.0))
    pose, followed = follow(Pose(), [holes, holes], [nudged.apply(holes)[[1]], nudged.apply(holes)[[6]]], was_open=(1, 6))
    assert followed and pose.shift == pytest.approx((0.010, 0.0), abs=1e-9)


def test_one_hole_alone_cannot_move_the_board_far():
    holes = lattice()
    far = Pose(0.0, (0.012, 0.0)).apply(holes)[[4]]  # further than a hole's radius: could be any hole, or no hole
    pose, followed = follow(Pose(), [holes], [far], was_open=(4,))
    assert not followed and pose == Pose()
    near = Pose(0.0, (0.004, 0.0)).apply(holes)[[4]]
    pose, followed = follow(Pose(), [holes], [near], was_open=(4,))
    assert followed and pose.shift == pytest.approx((0.004, 0.0), abs=1e-9)


def test_a_board_that_went_a_whole_spacing_is_followed_when_nothing_ties_it_to_its_old_place():
    holes = lattice()  # holes 0 and 3 are neighbors along x
    jumped = Pose(0.0, (PITCH, 0.0))
    # All nine holes were open when last seen, two seconds ago. Six of the nine
    # discs now lie exactly where other holes were, and three where no hole was:
    # only the jump lays a hole on every disc.
    pose, followed = follow(Pose(), [holes], [jumped.apply(holes)], was_open=range(9), ago=2.0)
    assert followed and hole_error(pose, jumped) < 0.001
    # Holes 0 and 3 open among seven plugged ones: the disc of hole 3 lies
    # beyond the grid, where the board as it was has no hole.
    back = Pose(0.0, (-PITCH, 0.0))
    pose, followed = follow(Pose(), [holes], [back.apply(holes)[[0, 3]]], was_open=(0, 3), was_plugged=(1, 2, 4, 5, 6, 7, 8), ago=2.0)
    assert followed and hole_error(pose, back) < 0.001
    # Seen open a tenth of a second ago, six holes still show a disc where they
    # were. A board does not jump a spacing in a tenth of a second: it is left
    # where it is. The reading is not confirmed, because three open holes cannot
    # have been plugged at once.
    pose, followed = follow(Pose(), [holes], [jumped.apply(holes)], was_open=range(9))
    assert not followed and pose == Pose()


def test_discs_that_fit_the_board_where_it_is_do_not_move_it_whatever_is_remembered():
    holes = lattice()
    # Holes 1 and 2 show their discs, a millimeter and a half off. A moment ago
    # both were read as plugged, hole 2 wrongly: a hand passing over it had hidden
    # its disc. Holes 7 and 8, two spacings along, were open and are under the
    # hand. Laid two spacings along, the board would show the same two discs with
    # no hole changed; where it is, two holes have changed at once. It has not
    # jumped two spacings between two looks: it is left where it is, and the
    # reading is not confirmed.
    discs = holes[[1, 2]] + [0.0015, 0.0]
    under_hand = (3, 4, 5, 6, 7, 8)
    pose, followed = follow(Pose(), [holes], [discs], was_open=(7, 8), was_plugged=(0, 1, 2, 3, 4, 6), hidden=under_hand)
    assert not followed and pose == Pose()
    # With hole 2 rightly remembered as open, the same discs confirm the board where it is.
    pose, followed = follow(Pose(), [holes], [discs], was_open=(2, 7, 8), was_plugged=(0, 1, 3, 4, 6), hidden=under_hand)
    assert followed and hole_error(pose, Pose()) < 0.002
    # A board that did jump by exactly one spacing, with every disc landing where
    # a hole was, cannot be determined from this. It is found out when a disc turns up
    # where no hole is (the case above), not by what is remembered.
    jumped = Pose(0.0, (PITCH, 0.0))
    pose, followed = follow(Pose(), [holes], [jumped.apply(holes)[[0, 3]]], was_open=(0, 3), was_plugged=(1, 2, 4, 5, 6, 7, 8))
    assert not followed and pose == Pose()


def test_a_dark_spot_beside_the_board_does_not_move_it_while_an_open_hole_shows_where_it_was():
    holes = lattice()
    # Holes 0 and 4 are open, the others plugged. A dark round spot lies beside
    # the board (a fitting, a shadow). One hole along and one across, and turned
    # by four degrees, the board would lay holes 4 and 8 on the two real discs
    # and hole 0 on the spot: three holes on discs instead of two.
    far = Pose(np.radians(-4.0), (-PITCH, -PITCH))
    assert (np.linalg.norm(far.apply(holes)[[4, 8]] - holes[[0, 4]], axis=1) < RADIUS).all()
    discs = np.vstack([holes[[0, 4]], far.apply(holes)[[0]]])
    plugged = (1, 2, 3, 5, 6, 7, 8)
    # Both holes were seen open a tenth of a second ago: the board is where it was.
    pose, followed = follow(Pose(), [holes], [discs], was_open=(0, 4), was_plugged=plugged)
    assert followed and hole_error(pose, Pose()) < 1e-6
    # Nothing was seen of the board for ten seconds: it may have gone anywhere,
    # and the pose that lays the most holes on discs is taken.
    pose, followed = follow(Pose(), [holes], [discs], was_open=(0, 4), was_plugged=plugged, ago=10.0)
    assert followed and hole_error(pose, far) < RADIUS


def test_a_peg_coming_out_beside_hidden_open_holes_does_not_shift_the_board():
    holes = lattice()  # holes 2, 5 and 8 lie in a row along x
    # Holes 5 and 8 are open. The hand hides hole 8 while it pulls the peg out of
    # hole 2. Discs now show on holes 2 and 5, which is also what holes 5 and 8
    # would show had the board jumped one spacing along the row.
    pose, followed = follow(Pose(), [holes], [holes[[2, 5]]], was_open=(5, 8), was_plugged=(0, 1, 2, 3, 4, 6, 7), hidden=(8,))
    assert followed and pose == Pose()
    # The same with the board knocked by 3 mm as the peg comes out.
    knocked = Pose(0.0, (0.0, 0.003))
    pose, followed = follow(Pose(), [holes], [knocked.apply(holes)[[2, 5]]], was_open=(5, 8), was_plugged=(0, 1, 2, 3, 4, 6, 7), hidden=(8,))
    assert followed and hole_error(pose, knocked) < 0.001


def test_the_pattern_of_open_holes_is_followed_far_and_through_a_turn():
    holes = lattice()
    far = Pose(np.radians(-11.0), (0.031, -0.038))
    # The four discs would also fit holes 0, 3, 4 and 7, with the board less far
    # away; three holes would then have had pegs put in at once.
    pose, followed = follow(Pose(), [holes], [far.apply(holes)[[1, 4, 5, 8]]], was_open=(1, 4, 5, 8))
    assert followed and hole_error(pose, far) < 0.001


def test_discs_far_from_their_holes_say_nothing_when_no_hole_was_known_open():
    holes = lattice()
    jumped = Pose(0.0, (0.6 * PITCH, 0.0)).apply(holes)[[0, 1, 3, 4]]  # each nearer to the next hole's place than to its own
    pose, followed = follow(Pose(), [holes], [jumped])
    assert not followed and pose == Pose()
    # Known to have been open, the same four are followed.
    pose, followed = follow(Pose(), [holes], [jumped], was_open=(0, 1, 3, 4))
    assert followed and hole_error(pose, Pose(0.0, (0.6 * PITCH, 0.0))) < 0.001
    # Holes open when last seen, however long ago, still make a pattern.
    pose, followed = follow(Pose(), [holes], [jumped], was_open=(0, 1, 3, 4), ago=30.0)
    assert followed and hole_error(pose, Pose(0.0, (0.6 * PITCH, 0.0))) < 0.001


def test_a_hole_that_opens_is_taken_at_its_place_only_when_nothing_speaks_against_it():
    holes = lattice()
    # All nine were plugged; a peg comes out of hole 5 and its disc shows near where expected.
    pose, followed = follow(Pose(), [holes], [holes[[5]] + [0.004, 0.0]], was_plugged=range(9))
    assert followed and pose.shift == pytest.approx((0.004, 0.0), abs=1e-9)
    # Holes 0 and 3 were open a moment ago and now lie in plain view without a
    # disc, while one turns up on hole 5, which was plugged: three holes cannot
    # have changed at once, and one disc does not say where the board went.
    pose, followed = follow(Pose(), [holes], [holes[[5]]], was_open=(0, 3), was_plugged=(1, 2, 4, 5, 6, 7, 8))
    assert not followed and pose == Pose()
    # With holes 0 and 3 under the hand, nothing speaks against the board standing still.
    pose, followed = follow(Pose(), [holes], [holes[[5]]], was_open=(0, 3), was_plugged=(1, 2, 4, 5, 6, 7, 8), hidden=(0, 3))
    assert followed and pose == Pose()


def test_holes_last_seen_long_ago_are_not_held_against_a_pose():
    holes = lattice()
    # Three holes that were open ten seconds ago, and have been out of sight
    # since, are in view again and plugged: pegs went in unseen, one after another.
    pose, followed = follow(Pose(), [holes], [holes[[5]]], was_open=(0, 3, 5, 6), ago=10.0)
    assert followed and pose == Pose()


def test_holes_changed_counts_pegs_put_in_and_taken_out():
    was_open, was_plugged = np.isfinite(seen(0, 1, 2)), np.isfinite(seen(3, 4, 5))
    on_disc, plugged = np.isfinite(seen(0, 3, 6)), np.isfinite(seen(1, 4, 7))
    # Hole 1 was open and is plugged, hole 3 was plugged and shows a disc. Hole 2
    # is out of sight, and holes 6 and 7 were not seen a moment ago.
    assert nhpt.holes_changed(on_disc, plugged, was_open, was_plugged) == 2


def test_a_disc_pulled_aside_by_a_peg_tip_does_not_turn_the_board():
    holes = lattice()
    for pull in (0.002, 0.004):  # within, and beyond, what still counts as lying on the hole
        shown = holes[[0, 3]] + np.array([[0.0, 0.0], [0.0, pull]])
        pose, followed = follow(Pose(), [holes], [shown], was_open=(0, 3))
        assert followed and pose.angle == 0.0 and hole_error(pose, Pose()) <= pull / 2 + 1e-9


def test_a_disc_pulled_aside_does_not_send_the_board_one_spacing_over():
    # Holes 2, 5 and 8 hold pegs, 5 and 8 out of sight under the hand for the last
    # 1.7 s; the other six are open. Their discs fit the board where it is, and
    # they fit as well one spacing over, where they would be holes 1, 2, 4, 5, 7
    # and 8. A peg tip at the mouth of one open hole pulls the middle of its disc
    # aside by 0.4 to 0.8 of the radius. Whatever the scatter of the measured
    # positions, the board has not moved.
    open_now = [0, 1, 3, 4, 6, 7]
    since_plugged = np.minimum(seen(2), seen(5, 8, ago=1.7))
    for trial in range(200):
        rng = np.random.default_rng(trial)
        found = lattice() + rng.normal(0.0, 0.00015, (9, 2))  # the holes as found, good to a tenth of a millimeter or two
        true = Pose(np.radians(rng.uniform(-0.6, 0.6)), tuple(rng.normal(0.0, 0.0005, 2)))
        discs = true.apply(lattice())[open_now] + rng.normal(0.0, 0.0004, (6, 2))
        direction = rng.uniform(0.0, 2.0 * np.pi)
        discs[rng.integers(6)] += rng.uniform(0.4, 0.8) * RADIUS * np.array([np.cos(direction), np.sin(direction)])

        def plugged(pose):
            on_disc = (np.linalg.norm(discs[:, None] - pose.apply(found)[None], axis=2) <= RADIUS).any(axis=0)
            # Holes 5 and 8 are under the hand. A place more than half a spacing
            # outside the grid is off the slab: no bare board is seen there.
            off_slab = (np.abs(pose.apply(found) - true.shift) > 1.5 * PITCH).any(axis=1)
            return ~on_disc & ~off_slab & ~np.isin(np.arange(9), [5, 8])

        pose, followed = nhpt.follow_board(Pose(), [found], [discs], PITCH, RADIUS, seen(*open_now), since_plugged, plugged)
        assert followed and np.linalg.norm(pose.apply(found) - true.apply(lattice()), axis=1).max() < RADIUS


def test_a_pose_is_fitted_to_the_discs_on_its_holes_but_not_to_one_pulled_far_aside():
    holes = lattice()
    moved = Pose(np.radians(2.0), (0.004, -0.003))
    discs = moved.apply(holes)[[0, 2, 4, 6, 8]]
    discs[2] += [0.8 * RADIUS, 0.0]  # the disc of hole 4, with a peg tip at its mouth
    start = Pose(0.0, (0.004, -0.003))
    loose = nhpt.settle(start, [holes], [discs], PITCH, RADIUS)  # all five discs lie on their holes
    assert 0.0005 < hole_error(loose, moved) < 0.002  # the pulled disc drags the fit along
    tight = nhpt.settle(loose, [holes], [discs], PITCH, nhpt.FOLLOWED_WITHIN * RADIUS)
    assert hole_error(tight, moved) < 1e-6  # fitted again to the four that lie close on their holes
    # Too few discs, too close together, to show a turn: the pose is only shifted.
    assert nhpt.settle(start, [holes], [discs[:1]], PITCH, RADIUS).angle == 0.0
    assert nhpt.settle(start, [holes], [discs[:1] + 0.02], PITCH, RADIUS) is None  # no disc on any hole
    assert nhpt.settle(None, [holes], [discs], PITCH, RADIUS) is None


def test_a_hole_opening_far_from_the_others_corrects_the_turn():
    holes = lattice()
    # The pose has drifted into a turn of 4 degrees about hole 0, unnoticed while
    # only holes 0 and 3, side by side, were open. Then the peg comes out of hole 8.
    about_0 = (holes - holes[0]) @ nhpt._rotation(np.radians(4.0)).T + holes[0]
    turned = nhpt.fit_pose(holes, about_0)
    assert np.linalg.norm(turned.apply(holes)[8] - holes[8]) > RADIUS  # the new disc is not where the pose puts hole 8
    pose, followed = follow(turned, [holes], [holes[[0, 3, 8]]], was_open=(0, 3), was_plugged=(1, 2, 4, 5, 6, 7, 8))
    assert followed and hole_error(pose, Pose()) < 0.001


def test_without_discs_the_pose_is_kept_unconfirmed():
    holes = lattice()
    kept = Pose(0.1, (0.01, 0.02))
    assert follow(kept, [holes], [np.zeros((0, 2))], was_open=(4,)) == (kept, False)
    assert follow(kept, [], [], was_open=(4,)) == (kept, False)  # no camera had a frame


def test_a_board_that_was_knocked_away_is_found_again():
    holes = lattice(angle_deg=15.0)
    holes = holes[nhpt.world_order(holes)] - holes.mean(axis=0)
    knocked = Pose(np.radians(9.0), (0.031, 0.013))
    still_open = [0, 2, 4, 5, 7]  # five holes open, in every row and column
    pose = nhpt.relocate(holes, knocked.apply(holes)[still_open], PITCH, Pose())
    assert pose is not None and np.allclose(pose.apply(holes), knocked.apply(holes), atol=0.0005)


def test_too_few_open_holes_do_not_say_where_the_board_went():
    holes = lattice()
    knocked = Pose(0.0, (0.03, 0.0)).apply(holes)
    assert nhpt.relocate(holes, knocked[[0, 1, 2, 3, 4, 5]], PITCH, Pose()) is None  # two rows only
    assert nhpt.relocate(holes, knocked[[0, 4, 8]], PITCH, Pose()) is None
    assert nhpt.relocate(holes, lattice(pitch=0.06)[[0, 1, 2, 3, 4, 5, 6, 7, 8]], PITCH, Pose()) is None  # another board's spacing


def test_pegs_hide_what_lies_behind_them_and_nothing_else():
    holes = lattice()  # rows along x: hole 0 at (-PITCH, -PITCH), hole 3 at (0, -PITCH)
    camera, height = np.array([-0.60, -PITCH]), 0.43  # looks along the row of holes 0, 3, 6
    hidden = nhpt.behind_pegs(holes, holes, camera, height, 0.04, 2.5 * RADIUS)
    assert hidden[3, 0] and hidden[6, 3]  # the next hole along the line of sight
    assert not hidden[0, 3] and not hidden[1, 0] and not hidden[4, 0]  # not the one in front, nor those beside
    # A camera looking steeply down sees over the pegs.
    steep = nhpt.behind_pegs(holes, holes, np.array([-0.10, -PITCH]), 1.5, 0.04, 2.5 * RADIUS)
    assert not steep[3, 0]
    # A peg straight below the camera hides its own hole and no other.
    overhead = nhpt.behind_pegs(holes, holes, holes[4], 1.5, 0.04, 2.5 * RADIUS)
    assert overhead[4, 4] and overhead[:, 4].sum() == 1


CAMERA_HEIGHT = 0.42
OBLIQUE, STEEP = np.array([-0.40, 0.0]), np.array([-0.10, 0.0])  # where on the board plane a camera is above


def depth_view(extra=None, floor=0.0, spacing=0.0015, camera_xy=OBLIQUE):
    """A depth sensor's readings around a hole at the origin: bare board on a fine
    grid, plus ``extra`` surfaces given as (x, y, height above the top)."""
    xs = np.arange(-0.05, 0.05, spacing)
    gx, gy = np.meshgrid(xs, xs)
    points = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, floor)])
    if extra is not None:
        extra = np.asarray(extra, dtype=float)
        # A raised surface hides the board behind it: drop the readings whose
        # line of sight it interrupts, then add its own.
        shadow = camera_xy + (extra[:, :2] - camera_xy) * (CAMERA_HEIGHT / (CAMERA_HEIGHT - extra[:, 2]))[:, None]
        hidden = (np.linalg.norm(points[:, None, :2] - shadow[None], axis=2) < spacing).any(axis=1)
        points = np.vstack([points[~hidden], extra])
    to_top = CAMERA_HEIGHT / (CAMERA_HEIGHT - points[:, 2])
    shadow = camera_xy + (points[:, :2] - camera_xy) * to_top[:, None]
    # One reading per 1.5 mm of board corresponds to this focal length at the range.
    away = np.hypot(np.linalg.norm(camera_xy), CAMERA_HEIGHT)
    focal = away / spacing * np.sqrt(away / CAMERA_HEIGHT)
    return DepthView(camera_xy, CAMERA_HEIGHT, focal, shadow, points[:, 2], points[:, :2])


def blob(center, half, height, spacing=0.0015):
    xs = np.arange(-half, half + 1e-9, spacing)
    gx, gy = np.meshgrid(xs, xs)
    return np.column_stack([center[0] + gx.ravel(), center[1] + gy.ravel(), np.full(gx.size, height)])


HOLE = np.zeros((1, 2))
RING = nhpt.RING_OUTER * RADIUS


def test_bare_board_around_a_hole_reads_as_clear():
    assert nhpt.bare_board(depth_view(), HOLE, RADIUS, RING, own_peg=True)[0] == 1


def test_a_hand_over_a_hole_covers_it_even_when_it_lies_low():
    hand = blob((0.0, 0.0), 0.03, 0.025)  # lower than a standing peg, as wide as a few fingers
    assert nhpt.bare_board(depth_view(hand), HOLE, RADIUS, RING, own_peg=True)[0] == 0


def test_a_hand_between_camera_and_hole_covers_it():
    hand = blob((-0.06, 0.0), 0.03, 0.06)  # not over the hole, but in the line of sight to it
    assert nhpt.bare_board(depth_view(hand), HOLE, RADIUS, RING, own_peg=True)[0] == 0


def test_a_hole_s_own_peg_does_not_cover_it():
    peg = np.array([[x, y, z] for z in np.arange(0.002, 0.031, 0.001) for x in (-0.003, 0.0, 0.003) for y in (-0.003, 0.0, 0.003)])
    assert nhpt.bare_board(depth_view(peg), HOLE, RADIUS, RING, own_peg=True)[0] == 1
    # A camera looking steeply down sees the whole peg within the ring around its
    # hole, where one looking from the side sees only its foot.
    steep = depth_view(peg, camera_xy=STEEP)
    assert nhpt.bare_board(steep, HOLE, RADIUS, RING, own_peg=True)[0] == 1
    # The same readings over a place that is no hole are something in the way.
    assert nhpt.bare_board(steep, HOLE, RADIUS, RING, own_peg=False)[0] == 0
    assert nhpt.bare_board(steep, HOLE, RADIUS, RADIUS, own_peg=False)[0] == 0


def test_a_peg_in_the_hole_in_front_covers_the_hole_behind_it():
    peg = np.array([[-PITCH + x, y, z] for z in np.arange(0.002, 0.040, 0.001) for x in (-0.003, 0.0, 0.003) for y in (-0.003, 0.0, 0.003)])
    assert nhpt.bare_board(depth_view(peg), HOLE, RADIUS, RING, own_peg=True)[0] == 0


def test_where_the_board_is_gone_the_hole_cannot_be_read():
    assert nhpt.bare_board(depth_view(floor=-TOP), HOLE, RADIUS, RING, own_peg=True)[0] == 0


def test_without_depth_readings_nothing_is_claimed():
    view = depth_view()
    far = np.linalg.norm(view.shadow, axis=1) > 2 * RING
    empty = DepthView(view.camera_xy, view.camera_height, view.focal, view.shadow[far], view.height[far], view.world[far])
    assert nhpt.bare_board(empty, HOLE, RADIUS, RING, own_peg=True)[0] == -1


def standing_peg(x=0.0, height=0.035, spacing=0.001):
    """Depth readings on a peg standing at (x, 0): its side facing a camera that
    stands at smaller x, and its top."""
    side = [[x - RADIUS * np.cos(a), RADIUS * np.sin(a), z] for z in np.arange(0.0, height, spacing) for a in np.linspace(-1.4, 1.4, 9)]
    top = [[x + u, v, height] for u in np.arange(-RADIUS, RADIUS + 1e-9, spacing) for v in np.arange(-RADIUS, RADIUS + 1e-9, spacing)
           if np.hypot(u, v) <= RADIUS]
    return np.array(side + top)


def test_a_peg_standing_in_a_hole_shows_on_the_board_behind_it():
    assert nhpt.standing_pegs(depth_view(standing_peg()), HOLE, RADIUS)[0] == 1
    assert nhpt.standing_pegs(depth_view(standing_peg(height=0.019)), HOLE, RADIUS)[0] == 1  # the shortest peg of any make
    assert nhpt.standing_pegs(depth_view(standing_peg(), camera_xy=STEEP), HOLE, RADIUS)[0] == 1
    # Read at half its height, as the depth sensors read these thin pegs, it still shows.
    peg = standing_peg() * [1.0, 1.0, 0.5]
    assert nhpt.standing_pegs(depth_view(peg), HOLE, RADIUS)[0] == 1


def test_bare_board_behind_a_hole_shows_that_no_peg_stands_in_it():
    assert nhpt.standing_pegs(depth_view(), HOLE, RADIUS)[0] == 0
    assert nhpt.standing_pegs(depth_view(camera_xy=STEEP), HOLE, RADIUS)[0] == 0
    # A peg in the next hole along the line of sight is not this hole's.
    assert nhpt.standing_pegs(depth_view(standing_peg(x=PITCH)), HOLE, RADIUS)[0] == 0
    assert nhpt.standing_pegs(depth_view(standing_peg(x=-PITCH)), HOLE, RADIUS)[0] == 0


def test_what_stands_between_camera_and_peg_is_not_taken_for_the_peg():
    assert nhpt.standing_pegs(depth_view(blob((-0.06, 0.0), 0.03, 0.06)), HOLE, RADIUS)[0] == -1  # a hand in the line of sight
    # A peg as tall as a hand's breadth in the hole in front shows where this
    # hole's peg would, and higher than this hole's own peg could.
    assert nhpt.standing_pegs(depth_view(standing_peg(x=-PITCH, height=0.08)), HOLE, RADIUS)[0] == -1
    # A camera looking from the side sees in under a hand held high over the hole.
    assert nhpt.standing_pegs(depth_view(blob((0.0, 0.0), 0.03, 0.06)), HOLE, RADIUS)[0] == 0


def test_fingers_lying_low_over_a_hole_read_like_its_peg():
    # They are as high above the board there as a peg is. The peg reader cannot
    # distinguish the two, which is why a reading with a hand within reach of the
    # hole is kept apart as weaker evidence (``interpret``).
    assert nhpt.standing_pegs(depth_view(blob((0.0, 0.0), 0.03, 0.02)), HOLE, RADIUS)[0] == 1


def tilted(view, rise_per_m, lift=0.0):
    """The same readings by a sensor that reads the board higher the farther it
    lies along x: ``lift`` above the level it has for the whole top at the hole."""
    return DepthView(view.camera_xy, view.camera_height, view.focal, view.shadow, view.height + lift + rise_per_m * view.shadow[:, 0], view.world)


def test_a_board_top_that_reads_high_is_not_a_peg():
    # Bare board that reads 8 mm above the one level the camera has for the whole
    # top, as it does at the far holes of some recordings: higher than a peg is
    # asked to stand out by, but no higher than the board beside the stretch.
    assert nhpt.standing_pegs(tilted(depth_view(), 0.1, lift=0.008), HOLE, RADIUS)[0] == 0
    # A peg rises above the board beside it wherever that board reads.
    assert nhpt.standing_pegs(tilted(depth_view(standing_peg()), 0.1, lift=0.008), HOLE, RADIUS)[0] == 1
    assert nhpt.standing_pegs(tilted(depth_view(standing_peg()), -0.1, lift=-0.008), HOLE, RADIUS)[0] == 1
    # Where something lies beside the stretch too, the board is taken at its own level.
    assert nhpt.standing_pegs(depth_view(blob((0.0, 0.0), 0.03, 0.02)), HOLE, RADIUS)[0] == 1


def test_without_depth_readings_no_peg_is_claimed_or_denied():
    view = depth_view(standing_peg())
    far = np.linalg.norm(view.shadow, axis=1) > 0.03
    empty = DepthView(view.camera_xy, view.camera_height, view.focal, view.shadow[far], view.height[far], view.world[far])
    assert nhpt.standing_pegs(empty, HOLE, RADIUS)[0] == -1


# ---------------------------------------------------------------------------------
# From what the cameras show to the state of each hole
# ---------------------------------------------------------------------------------

HOLES = lattice()  # hole k at row k // 3 (along x), column k % 3 (along y)
SERIALS = ("front", "side")
# Both cameras are high above the board, so that no peg hides a hole from them,
# unless a test moves one down.
OVERHEAD = {"front": np.array([0.0, 0.0, 2.0]), "side": np.array([0.05, 0.0, 2.0])}


def board(serials=SERIALS):
    views = {serial: View(np.zeros(2), HOLES.copy(), np.full(9, 0.45), TOP) for serial in serials}
    return Board(TOP, PITCH, RADIUS, np.zeros(2), HOLES.copy(), views, found_at=0.0)


def observation(t=0.0, serials=SERIALS, disc=None, sight=None, peg=None, stray=None, held=None, followed=True, pose=Pose()):
    """What the cameras show at one instant; by default nine open holes in plain
    view, and a depth sensor that cannot tell whether pegs stand in them."""
    def per_camera(value, default, dtype):
        value = {} if value is None else value
        return {s: np.asarray(value.get(s, np.full(9, default)), dtype=dtype) for s in serials}
    return Observation(float(t), pose, followed, per_camera(disc, 1.0, float), per_camera(sight, 1, np.int8),
                       per_camera(peg, -1, np.int8), per_camera(stray, False, bool),
                       np.zeros(9, bool) if held is None else np.asarray(held, bool), np.full(9, np.nan), np.full(9, np.nan))


def with_hole(k, value, default):
    out = np.full(9, default, dtype=float)
    out[k] = value
    return out


def test_a_disc_is_an_empty_hole_and_no_disc_in_bare_board_a_filled_one():
    states, views = nhpt.interpret(board(), OVERHEAD, [observation(disc={s: with_hole(4, 0.0, 1.0) for s in SERIALS})])
    assert states[0, 4] == _FILLED and (np.delete(states[0], 4) == _EMPTY).all()
    assert views["front"][0, 4] == _FILLED and views["side"][0, 0] == _EMPTY


def test_a_half_covered_hole_is_neither():
    states, _ = nhpt.interpret(board(), OVERHEAD, [observation(disc={s: with_hole(4, 0.45, 1.0) for s in SERIALS})])
    assert states[0, 4] == _UNKNOWN


def test_no_disc_under_a_hand_says_nothing():
    covered = {s: with_hole(2, 0, 1) for s in SERIALS}
    states, _ = nhpt.interpret(board(), OVERHEAD, [observation(disc={s: with_hole(2, 0.0, 1.0) for s in SERIALS}, sight=covered)])
    assert states[0, 2] == _UNKNOWN
    unread = {s: with_hole(2, -1, 1) for s in SERIALS}
    states, _ = nhpt.interpret(board(), OVERHEAD, [observation(disc={s: with_hole(2, 0.0, 1.0) for s in SERIALS}, sight=unread)])
    assert states[0, 2] == _UNKNOWN


def test_a_dark_patch_on_a_hand_is_not_an_open_hole():
    states, _ = nhpt.interpret(board(), OVERHEAD, [observation(disc={s: with_hole(2, np.nan, 1.0) for s in SERIALS})])
    assert states[0, 2] == _UNKNOWN


def test_each_camera_speaks_where_the_other_cannot_tell():
    seen = observation(disc={"front": with_hole(5, 0.0, 1.0), "side": with_hole(5, 0.0, 1.0)},
                       sight={"side": with_hole(5, 0, 1)})  # the side camera's view of hole 5 is blocked
    states, views = nhpt.interpret(board(), OVERHEAD, [seen])
    assert states[0, 5] == _FILLED and views["side"][0, 5] == _UNKNOWN


def test_cameras_that_contradict_each_other_leave_the_hole_unread():
    seen = observation(disc={"front": with_hole(5, 0.0, 1.0), "side": with_hole(5, 1.0, 1.0)})
    states, views = nhpt.interpret(board(), OVERHEAD, [seen])
    assert views["front"][0, 5] == _FILLED and views["side"][0, 5] == _EMPTY and states[0, 5] == _UNKNOWN


def test_a_peg_within_reach_of_a_hand_is_weaker_evidence():
    held = np.zeros(9, bool)
    held[4] = True
    states, _ = nhpt.interpret(board(), OVERHEAD, [observation(disc={s: with_hole(4, 0.0, 1.0) for s in SERIALS}, held=held)])
    assert states[0, 4] == _HELD


def test_a_camera_cannot_vouch_for_a_hole_behind_a_possible_peg():
    cameras = dict(OVERHEAD, side=np.array([-0.60, -PITCH, 0.45]))  # looks low along holes 0, 3, 6
    plugged = np.ones(9)
    plugged[[0, 3]] = 0.0
    # The front camera cannot see hole 3 at all here; the side camera sees no disc
    # at hole 3, but hole 0 in front of it may hold a peg.
    seen = observation(disc={"front": plugged, "side": plugged}, sight={"front": with_hole(3, 0, 1)})
    states, views = nhpt.interpret(board(), cameras, [seen])
    assert views["side"][0, 0] == _FILLED and views["side"][0, 3] == _UNKNOWN and states[0, 3] == _UNKNOWN
    # With hole 0 seen open there is no peg to hide hole 3.
    seen = observation(disc={"front": with_hole(3, 0.0, 1.0), "side": with_hole(3, 0.0, 1.0)}, sight={"front": with_hole(3, 0, 1)})
    assert nhpt.interpret(board(), cameras, [seen])[1]["side"][0, 3] == _FILLED


def test_holes_are_not_called_filled_while_the_board_is_astray():
    stray = {"front": with_hole(1, True, False)}
    lost = observation(disc={s: np.zeros(9) for s in SERIALS}, stray=stray, followed=False)
    assert lost.lost and (nhpt.interpret(board(), OVERHEAD, [lost])[0] == _UNKNOWN).all()
    # All nine plugged and nothing odd in sight is not "astray".
    full = observation(disc={s: np.zeros(9) for s in SERIALS}, followed=False)
    assert not full.lost and (nhpt.interpret(board(), OVERHEAD, [full])[0] == _FILLED).all()


def test_a_peg_seen_standing_fills_a_hole_whose_mouth_is_hidden():
    # Hole 3 lies behind the peg of hole 0 for the one camera: its disc is out of
    # sight and something blocks the view of the board around it.
    seen = observation(serials=("front",), disc={"front": with_hole(3, 0.0, 1.0)}, sight={"front": with_hole(3, 0, 1)},
                       peg={"front": with_hole(3, 1, -1)})
    states, views = nhpt.interpret(board(("front",)), OVERHEAD, [seen])
    assert states[0, 3] == _FILLED and views["front"][0, 3] == _FILLED
    # Without the peg in sight the hole cannot be read.
    unseen = observation(serials=("front",), disc={"front": with_hole(3, 0.0, 1.0)}, sight={"front": with_hole(3, 0, 1)})
    assert nhpt.interpret(board(("front",)), OVERHEAD, [unseen])[0][0, 3] == _UNKNOWN


def test_a_disc_and_a_peg_at_one_hole_contradict_each_other():
    seen = observation(peg={s: with_hole(4, 1, -1) for s in SERIALS})  # all discs seen, and a peg in hole 4
    states, _ = nhpt.interpret(board(), OVERHEAD, [seen])
    assert states[0, 4] == _UNKNOWN and (np.delete(states[0], 4) == _EMPTY).all()


def test_a_tall_peg_in_front_may_be_what_shows_behind_the_next_hole():
    low = dict(OVERHEAD, side=np.array([-0.72, -PITCH, 0.46]))  # looks low along holes 0, 3, 6, like the demo's side camera
    # Neither hole 0 nor hole 3 shows a disc; the side camera sees a peg at both.
    discs = {"front": np.full(9, np.nan), "side": with_hole(0, 0.0, 1.0) * with_hole(3, 0.0, 1.0)}
    pegs = {"side": np.array([1, -1, -1, 1, -1, -1, -1, -1, -1])}
    seen = observation(disc=discs, sight={s: np.zeros(9) for s in SERIALS}, peg=pegs)
    states, _ = nhpt.interpret(board(), low, [seen])
    assert states[0, 0] == _FILLED and states[0, 3] == _UNKNOWN
    # A camera looking down more steeply sees past the tallest peg.
    steep = dict(OVERHEAD, side=np.array([-0.55, -PITCH, 0.48]))
    assert nhpt.interpret(board(), steep, [seen])[0][0, 3] == _FILLED


def plugged_then_passed(peg_when_plugged):
    """Readings of one camera, ten a second: hole 4 holds a peg for a second, with
    the depth sensor showing ``peg_when_plugged`` there; later a hand passes over
    the open hole 7 and hides its disc while the sensor shows bare board all round."""
    readings = []
    for i in range(40):
        disc, peg, held = np.ones(9), np.zeros(9), np.zeros(9, bool)
        if 5 <= i < 15:
            disc[4], peg[4] = 0.0, peg_when_plugged
        if 25 <= i < 30:
            disc[7], held[7] = 0.0, True
        readings.append(observation(i * STEP, ("front",), {"front": disc}, peg={"front": peg}, held=held))
    return readings


def test_a_camera_that_shows_the_pegs_is_believed_when_it_shows_none():
    states, _ = nhpt.interpret(board(("front",)), OVERHEAD, plugged_then_passed(peg_when_plugged=1))
    assert (states[5:15, 4] == _FILLED).all()
    assert (states[25:30, 7] == _UNKNOWN).all()  # no disc, but no peg either: a misreading at the hand's edge


def test_a_camera_that_does_not_show_the_pegs_is_not_asked_for_them():
    # Pegs too thin for the depth sensor: it shows bare board where they are.
    states, _ = nhpt.interpret(board(("front",)), OVERHEAD, plugged_then_passed(peg_when_plugged=0))
    assert (states[5:15, 4] == _FILLED).all()
    assert (states[25:30, 7] == _HELD).all()  # weak evidence, as any reading with a hand at the hole


def test_with_a_hand_at_the_hole_a_missing_disc_needs_the_peg_to_be_seen():
    readings = plugged_then_passed(peg_when_plugged=1)
    for i in range(25, 30):
        readings[i].peg["front"][7] = -1  # the hand is in the way of the depth sensor too
    assert (nhpt.interpret(board(("front",)), OVERHEAD, readings)[0][25:30, 7] == _UNKNOWN).all()
    for i in range(25, 30):
        readings[i].peg["front"][7] = 1  # the peg is seen standing between the fingers
    assert (nhpt.interpret(board(("front",)), OVERHEAD, readings)[0][25:30, 7] == _HELD).all()


def hidden_mouth(peg_at_3, followed=True, peg_elsewhere=1, held=()):
    """Readings of one camera, ten a second for a second. Pegs stand in holes 0, 1
    and 2 and are seen there. The mouth of hole 3 is out of sight behind the peg
    of hole 0, and the depth sensor reads ``peg_at_3`` where its peg would stand."""
    disc, sight, peg = np.ones(9), np.ones(9), np.full(9, -1)
    disc[[0, 1, 2]], peg[[0, 1, 2]] = 0.0, peg_elsewhere
    disc[3], sight[3], peg[3] = np.nan, 0, peg_at_3
    return [observation(i * STEP, ("front",), {"front": disc}, {"front": sight}, {"front": peg}, held=np.isin(np.arange(9), list(held)),
                        followed=followed) for i in range(10)]


def test_bare_board_where_its_peg_would_stand_shows_a_hidden_hole_to_be_empty():
    low = {"front": np.array([-0.55, -PITCH, 0.48])}  # looks along holes 0, 3 and 6
    states, _ = nhpt.interpret(board(("front",)), low, hidden_mouth(peg_at_3=0))
    assert (states[:, 3] == _EMPTY).all() and (states[:, 0] == _FILLED).all()
    # The sensor cannot decide (a hand in the way, readings that are neither), so the hole cannot be read.
    assert (nhpt.interpret(board(("front",)), low, hidden_mouth(peg_at_3=-1))[0][:, 3] == _UNKNOWN).all()
    # A hand at the hole changes nothing: there is no peg where the board shows bare.
    assert (nhpt.interpret(board(("front",)), low, hidden_mouth(peg_at_3=0, held=[3]))[0][:, 3] == _EMPTY).all()


def test_bare_board_says_nothing_when_the_board_may_not_be_where_it_is_taken_to_be():
    low = {"front": np.array([-0.55, -PITCH, 0.48])}
    # No disc confirms the board at these instants, but pegs rise where they are expected: it is in place.
    states, _ = nhpt.interpret(board(("front",)), low, hidden_mouth(peg_at_3=0, followed=False))
    assert (states[:, 3] == _EMPTY).all()
    # Neither a disc nor a peg where one is expected: the board may have been pushed
    # from under all of them, and bare board where a peg was looked for proves nothing.
    readings = hidden_mouth(peg_at_3=0, followed=False, peg_elsewhere=0)
    for seen in readings[5:]:
        seen.disc["front"][[0, 1, 2]] = np.nan  # the mouths of the standing pegs' holes out of sight too
    shown = hidden_mouth(peg_at_3=0)  # the sensor does show these pegs, earlier in the recording
    states, _ = nhpt.interpret(board(("front",)), low, shown + [replace(seen, time=seen.time + 1.0) for seen in readings[5:]])
    assert (states[:10, 3] == _EMPTY).all() and (states[10:, 3] == _UNKNOWN).all()


def test_a_sensor_that_does_not_show_the_pegs_does_not_show_their_absence():
    low = {"front": np.array([-0.55, -PITCH, 0.48])}
    # Holes 0, 1 and 2 are seen plugged in plain view, and the sensor shows bare board where their pegs are.
    states, _ = nhpt.interpret(board(("front",)), low, hidden_mouth(peg_at_3=0, peg_elsewhere=0))
    assert (states[:, 3] == _UNKNOWN).all() and (states[:, 0] == _FILLED).all()


def test_a_missing_disc_in_plain_view_and_no_peg_contradict_each_other():
    # Hole 7 shows no disc although bare board is seen all around it, and no peg
    # where one would be: neither filled nor empty.
    states, _ = nhpt.interpret(board(("front",)), OVERHEAD, plugged_then_passed(peg_when_plugged=1))
    assert (states[25:30, 7] == _UNKNOWN).all()


def as_seen(disc, sight=None, peg=None, held=(), eye=(-0.55, -PITCH, 0.48)):
    """What one camera's reading leaves in the memory of the board: the holes seen
    open and the holes seen plugged. The camera looks along holes 0, 3 and 6,
    steeply enough to see past the tallest peg unless ``eye`` puts it lower."""
    reading = observation(serials=("front",), disc={"front": disc}, sight=None if sight is None else {"front": sight},
                          peg=None if peg is None else {"front": peg}, held=np.isin(np.arange(9), list(held)))
    return nhpt.holes_as_seen(reading.disc, reading.sight, reading.peg, reading.held, {"front": HOLES},
                              {"front": (np.array(eye[:2]), eye[2] - TOP)}, RADIUS)


def test_a_disc_is_remembered_as_an_open_hole_and_its_absence_in_bare_board_as_a_plugged_one():
    disc = np.zeros(9)
    disc[[6, 7, 8]] = 1.0
    disc[5] = 0.45  # half covered: neither
    was_open, was_plugged = as_seen(disc)
    assert list(np.nonzero(was_open)[0]) == [6, 7, 8] and list(np.nonzero(was_plugged)[0]) == [0, 1, 2, 3, 4]


def test_a_hole_behind_standing_pegs_is_remembered_by_its_peg():
    # Pegs are in holes 0 and 3. The peg of hole 0 hides the mouth of hole 3 and
    # blocks the view of the board around it; the depth sensor shows the peg of hole 3.
    disc, sight, peg = np.ones(9), np.ones(9), np.full(9, -1)
    disc[[0, 3]], sight[3], peg[3] = 0.0, 0, 1
    assert list(np.nonzero(as_seen(disc, sight, peg)[1])[0]) == [0, 3]
    # With the sensor unable to decide, nothing is known of hole 3.
    assert list(np.nonzero(as_seen(disc, sight)[1])[0]) == [0]
    # Fingers within reach of the hole may be what shows there.
    assert list(np.nonzero(as_seen(disc, sight, peg, held=(3,))[1])[0]) == [0]
    # From lower down, the tall peg of hole 0 may be what shows behind hole 3.
    assert list(np.nonzero(as_seen(disc, sight, peg, eye=(-0.72, -PITCH, 0.46))[1])[0]) == [0]


def test_a_hole_seen_open_is_remembered_as_open_whatever_shows_behind_it():
    was_open, was_plugged = as_seen(np.ones(9), peg=with_hole(4, 1, -1))  # all discs seen, and something like a peg at hole 4
    assert was_open.all() and not was_plugged.any()


def test_a_disc_on_no_hole_speaks_against_the_pose_however_far_it_lies():
    near, off = nhpt.discs_off_holes(HOLES[[1, 4]] + [0.002, 0.0], HOLES, RADIUS, PITCH)  # discs on their holes
    assert not near.any() and not off
    # A centimeter from hole 5: the board has moved from under that hole.
    near, off = nhpt.discs_off_holes(HOLES[[5]] + [0.0, 0.010], HOLES, RADIUS, PITCH)
    assert list(np.nonzero(near)[0]) == [5] and off
    # A whole spacing beyond the grid, where a hole would lie had the board been
    # taken to be one spacing from where it is: near no hole, and yet unexplained.
    near, off = nhpt.discs_off_holes(HOLES[[2, 5, 8]] + [0.0, PITCH], HOLES, RADIUS, PITCH)
    assert not near.any() and off
    assert not nhpt.discs_off_holes(np.zeros((0, 2)), HOLES, RADIUS, PITCH)[1]


def test_readings_lost_after_a_knock_are_made_again_from_where_the_board_was_found(monkeypatch):
    # The board is found at the end of a 10 s recording and followed backward. It
    # had been knocked by a centimeter at 5 s, while all nine holes were plugged
    # (4 s to 6 s). Before that, one hole was open from 3 s (too little to say
    # where the board is, and hidden by the hand for a moment at 3.5 s) and all
    # nine before 3 s.
    knocked = Pose(0.0, (0.010, 0.0))

    def observe(scene, board, t, last, joints):
        true = Pose() if t >= 5.0 else knocked
        pose = last.pose if last is not None else Pose()
        discs_show = not (4.0 <= t <= 6.0 or 3.4 <= t <= 3.6)
        relocated = t < 3.0  # nine discs say where the board is, wherever it was thought to be
        followed = discs_show and (pose == true or relocated)
        astray = discs_show and not followed  # discs off the holes and none on them
        return observation(t, ("front",), stray={"front": np.full(9, astray)}, followed=followed, pose=true if followed else pose)

    monkeypatch.setattr(nhpt, "observe", observe)
    stamps = np.arange(0.0, 10.0, 1.0 / 30.0)
    scene = SimpleNamespace(serials=["front"], cameras={"front": SimpleNamespace(color_time=stamps, serial="front")},
                            rig=SimpleNamespace(time_offset_s={}, reference="front"), camera_position=lambda s: OVERHEAD[s])
    found_last = Board(TOP, PITCH, RADIUS, np.zeros(2), HOLES.copy(), board(("front",)).views, found_at=stamps[-1])
    readings = nhpt.read_board(scene, Skeleton3D(stamps, [], ["front"]), found_last)
    assert not any(seen.lost for seen in readings)
    assert all(seen.pose == knocked for seen in readings if seen.time < 4.0)
    assert all(seen.pose == Pose() for seen in readings if seen.time > 6.0)


# ---------------------------------------------------------------------------------
# From states to events
# ---------------------------------------------------------------------------------


def codes(text):
    """Readings of one hole, ten a second: o empty, F filled, h filled with a hand
    in reach, . cannot tell."""
    return np.arange(len(text)) * STEP, np.array([".oFh".index(c) for c in text], dtype=np.int8)


def test_hidden_stretches_do_not_break_a_state():
    runs = nhpt.state_runs(*codes("ooo....ooo..FFFF"))
    assert [(r.filled, round(r.first, 1), round(r.last, 1)) for r in runs] == [(False, 0.0, 0.9), (True, 1.2, 1.5)]


def test_a_state_too_brief_to_be_real_is_dropped():
    runs = nhpt.state_runs(*codes("ooooFooooo"))
    assert len(runs) == 1 and not runs[0].filled and runs[0].last == pytest.approx(0.9)
    # Two misreadings far apart with nothing but hidden time between them would
    # make a long run; three tenths of a second of readings does make one.
    assert len(nhpt.state_runs(*codes("ooooFFFFoooo"))) == 3


def test_one_reading_on_its_own_does_not_begin_a_state():
    # The hole cannot be read for a second and a half, apart from one reading as
    # "filled" in the middle: an arm passing shows in one depth image where the
    # peg would. The peg is in when it is read there twice in a row.
    times, hole = codes("ooo....F..........FFFF")
    assert [(r.filled, round(r.first, 1)) for r in nhpt.state_runs(times, hole)] == [(False, 0.0), (True, 1.8)]
    (change,) = nhpt.hole_changes(0, times, hole)
    assert change.last_old == pytest.approx(0.2) and change.first_new == pytest.approx(1.8)
    # Read twice within MIN_STATE_S, the state was there.
    times, hole = codes("ooo....FF.........FFFF")
    assert nhpt.state_runs(times, hole)[1].first == pytest.approx(0.7)
    # One open sighting alone does not end a peg's stay either.
    assert [r.filled for r in nhpt.state_runs(*codes("FFFF....o....FFFF"))] == [True]
    assert [r.filled for r in nhpt.state_runs(*codes("FFFF....ooo..FFFF"))] == [True, False, True]


def test_an_insertion_spans_from_the_last_open_sighting_to_the_peg_standing_free():
    (change,) = nhpt.hole_changes(3, *codes("oooo..hhhFFFF"))
    assert (change.hole, change.kind, change.hand_stayed) == (3, "insert", False)
    assert change.earliest == pytest.approx(0.3) and change.latest == pytest.approx(0.9)
    assert change.last_old == pytest.approx(0.3) and change.first_new == pytest.approx(0.6)


def test_a_removal_spans_from_the_peg_last_standing_free_to_the_open_hole():
    insert, remove = nhpt.hole_changes(0, *codes("oooFFFFhh.ooo"))
    assert remove.kind == "remove" and remove.earliest == pytest.approx(0.6) and remove.latest == pytest.approx(1.0)
    assert insert.latest == pytest.approx(0.3)


def test_a_state_seen_too_briefly_before_the_recording_ends_is_not_yet_an_event():
    # The hole is seen open for a tenth of a second at the very end. Two readings
    # could be a misreading as well as a peg just pulled, so no removal is claimed.
    assert nhpt.hole_changes(0, *codes("FFFFFFFFoo")) == []
    assert [c.kind for c in nhpt.hole_changes(0, *codes("FFFFFFFFooo"))] == ["remove"]


def test_a_peg_that_was_never_let_go_is_marked():
    insert, remove = nhpt.hole_changes(0, *codes("ooo.hhhh.ooo"))
    assert insert.hand_stayed and remove.hand_stayed
    # All that is known: in before the hole was last seen plugged, out after it was first.
    assert insert.earliest == pytest.approx(0.2) and insert.latest == pytest.approx(0.7)
    assert remove.earliest == pytest.approx(0.4) and remove.latest == pytest.approx(0.9)


def test_several_cycles_at_one_hole_are_all_reported():
    kinds = [c.kind for c in nhpt.hole_changes(0, *codes("oooFFFFooooFFFFooo"))]
    assert kinds == ["insert", "remove", "insert", "remove"]


def test_a_peg_does_not_come_out_and_go_back_with_nothing_at_its_hole():
    # A seated peg reads as gone for 0.6 s, as when the camera is knocked, with nothing within reach of its hole.
    times, hole = codes("FFFFFFooooooFFFFFF")
    nobody = np.zeros(len(times), dtype=bool)
    assert nhpt.untouched(times, hole, nobody) == list(range(6, 12))
    # With something within reach at any moment from the last sight of the peg to the next, it may have been moved.
    reached = nobody.copy()
    reached[5] = True
    assert nhpt.untouched(times, hole, reached) == []
    # A peg put in and taken out again by nobody was not there either, however often that seems to happen.
    times, hole = codes("oooFFFooooFFFooo")
    assert nhpt.untouched(times, hole, np.zeros(len(times), dtype=bool)) == [3, 4, 5, 10, 11, 12]
    # Nothing is claimed at the ends of the recording, where the state before or after is not seen.
    times, hole = codes("FFFoooooo")
    assert nhpt.untouched(times, hole, np.zeros(len(times), dtype=bool)) == []


def test_a_peg_seen_for_longer_than_a_knocked_camera_shakes_was_there_whether_or_not_a_hand_was_seen():
    # From the last open sighting to the first after, a stretch a little within MISREAD_MAX_S is a misreading.
    within = round(nhpt.MISREAD_MAX_S / STEP) - 2
    times, hole = codes("ooo" + "F" * within + "ooo")
    assert times[3 + within] - times[2] == pytest.approx(nhpt.MISREAD_MAX_S - STEP)
    assert nhpt.untouched(times, hole, np.zeros(len(times), dtype=bool)) == list(range(3, 3 + within))
    # A little longer, and the peg may have been put in and taken out by a hand that no camera placed.
    times, hole = codes("ooo" + "F" * (within + 2) + "ooo")
    assert times[5 + within] - times[2] == pytest.approx(nhpt.MISREAD_MAX_S + STEP)
    assert nhpt.untouched(times, hole, np.zeros(len(times), dtype=bool)) == []
    # The same for a seated peg that seems to be gone.
    times, hole = codes("FFF" + "o" * within + "FFF")
    assert nhpt.untouched(times, hole, np.zeros(len(times), dtype=bool)) == list(range(3, 3 + within))
    times, hole = codes("FFF" + "o" * (within + 2) + "FFF")
    assert nhpt.untouched(times, hole, np.zeros(len(times), dtype=bool)) == []


def test_a_peg_put_in_and_taken_out_by_a_hand_nobody_saw_is_counted(monkeypatch):
    # The last peg in, that of hole 1, is the first out, and it is put in and taken out with nothing seen within reach
    # of its hole: the hand was not tracked there and the depth sensor did not show it. It was in the hole for 2 s.
    events = whole_test(out_order=(0, 6, 7, 8, 5, 2, 1, 4, 3))
    observations, skeleton = script(events, events[-1][0] + 4.0)
    for seen in observations:
        seen.held[0] = False
    assert events[8][2] == events[9][2] == 0 and events[9][0] - events[8][0] == pytest.approx(2.0)
    result = analyze(monkeypatch, observations, skeleton)
    assert [(e.kind, e.site) for e in result.events] == [(kind, hole) for _, kind, hole in events]
    assert result.trial.progress == "9 placed, 9 taken out" and result.counts["pegs_placed"].value == 9


def test_blind_gaps_are_where_a_peg_may_have_stood_unseen():
    long_gap = "." * 25
    times, hole = codes("ooo" + long_gap + "ooo")
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == [pytest.approx((0.2, 2.8))]
    # Between a filled and an empty reading lies an event, with its own span.
    times, hole = codes("FFF" + long_gap + "ooo")
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == []
    times, hole = codes("FFF" + long_gap + "FFF")
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == []
    # Short gaps, as when a hand passes, do not count.
    times, hole = codes("ooo....ooo")
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == []


def test_a_hole_out_of_sight_at_either_end_of_the_recording_is_a_blind_gap():
    times, hole = codes("." * 15 + "ooooo" + "." * 15)
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == [pytest.approx((0.0, 1.5)), pytest.approx((1.9, 3.4))]
    times, hole = codes("." * 30)
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == [pytest.approx((0.0, 2.9))]
    # At the ends a short stretch is enough: a peg standing in the hole when the
    # recording starts needs only to be pulled out to go uncounted.
    times, hole = codes("...." + "ooooo")
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == [pytest.approx((0.0, 0.4))]
    times, hole = codes("." + "ooooo")
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == []
    # Next to a sighting of the peg nothing can have gone uncounted.
    times, hole = codes("." * 15 + "FFFFF" + "." * 15)
    assert nhpt.blind_gaps(times, hole, 0.0, times[-1]) == []


# ---------------------------------------------------------------------------------
# A scripted test: readings and a hand for which the whole answer is known
# ---------------------------------------------------------------------------------

DISH = np.array([0.0, 0.16])  # beside the board
REST = np.array([0.30, 0.30])  # where the hand lies when it is not working, clear of board and dish
HANDLING_S = 0.4  # the hand is at a hole for this long either side of an event
ORDER = (6, 7, 8, 5, 2, 1, 4, 3, 0)  # the order of the demo recording


def hand_track(times, visits, side="right", tracked_from=0.0):
    """A hand whose fingertips are at the given (time, x, y, z) points and move in
    straight lines between them."""
    visits = np.array(sorted(visits))
    tip = np.stack([np.interp(times, visits[:, 0], visits[:, k]) for k in (1, 2, 3)], axis=1)
    xyz = np.repeat(tip[:, None, :], 21, axis=1)
    xyz[times < tracked_from] = np.nan
    state = np.where(np.isfinite(xyz).all(-1), TWO_VIEWS, 0).astype(np.uint8)
    return Hand3D(side, {}, xyz, np.full(state.shape, 3.0), state, np.zeros(state.shape, bool))


def script(events, duration, serials=SERIALS, hands=True, already_in=(), tracked_from=0.0, stays_at=None, detour=(), first_from=DISH,
           last_back_to=DISH):
    """Readings and a hand for a list of (time, kind, hole).

    The hand comes from its resting place, fetches each peg from the dish (the
    peg of the first event from ``first_from``), is at the hole for HANDLING_S
    either side of the event (hiding it from both cameras), takes each peg it
    pulls out back to the dish (the peg of the last event to ``last_back_to``),
    and goes to rest when it is done. With
    ``stays_at`` it goes on to that hole instead and is still there, covering
    it, when the recording ends. ``detour`` adds places the fingertips are at
    besides, as (time, x, y, z).
    """
    times = np.round(np.arange(0.0, duration, STEP), 3)
    hole_top = np.column_stack([HOLES, np.full(9, TOP)])
    visits = [(0.0, *REST, 0.05), *detour]
    for n, (t, kind, hole) in enumerate(events):
        at_dish = t - 1.0 if kind == "insert" else t + 1.0
        place = last_back_to if n == len(events) - 1 else first_from if n == 0 else DISH
        visits += [(at_dish - 0.15, *place, 0.10), (at_dish, *place, TOP + 0.005), (at_dish + 0.15, *place, 0.10)]
        visits += [(t - HANDLING_S, *HOLES[hole], TOP + 0.05), (t + HANDLING_S, *HOLES[hole], TOP + 0.05)]
    done = max(visit[0] for visit in visits) + 0.3
    last_place = REST if stays_at is None else HOLES[stays_at]
    visits += [(done, *last_place, 0.05 if stays_at is None else TOP + 0.05), (max(duration, done + STEP), *last_place, TOP + 0.05)]
    hand = hand_track(times, visits, tracked_from=tracked_from)
    tip = hand.xyz[:, 0]
    observations = []
    for i, t in enumerate(times):
        filled = np.zeros(9, bool)
        filled[list(already_in)] = True
        for when, kind, hole in events:
            if when <= t:
                filled[hole] = kind == "insert"
        with np.errstate(invalid="ignore"):
            distance = np.linalg.norm(hole_top - tip[i], axis=1)
        held = np.nan_to_num(distance, nan=np.inf) < nhpt.HELD_PEG_REACH_M
        handled = np.array([any(abs(t - when) < HANDLING_S and hole == k for when, _, hole in events) for k in range(9)])
        if stays_at is not None:
            handled[stays_at] |= t >= done
        disc = {s: np.where(filled | handled, 0.0, 1.0) for s in serials}
        sight = {s: np.where(handled, 0, 1) for s in serials}
        observations.append(observation(t, serials, disc, sight, held=held))
    skeleton = Skeleton3D(times, [hand] if hands else [], list(serials))
    return observations, skeleton


def analyze(monkeypatch, observations, skeleton, serials=SERIALS, review=None, rules=None):
    """Run the analysis on scripted observations in place of a recording."""
    monkeypatch.setattr(nhpt, "read_board", lambda scene, skeleton, board: observations)
    stamps = np.array([o.time for o in observations])
    scene = SimpleNamespace(serials=list(serials), cameras={s: SimpleNamespace(color_time=stamps) for s in serials},
                            rig=SimpleNamespace(time_offset_s={}, reference=serials[0]), camera_position=lambda s: OVERHEAD[s])
    sites = [[float(x), float(y), TOP] for x, y in HOLES]
    apparatus = {"score": 1.0, "board_top_m": TOP, "hole_pitch_m": PITCH, "hole_radius_m": RADIUS, "holes": sites, "found_at_s": 0.0,
                 "cameras": {s: {"holes": HOLES.tolist(), "contrast": [0.45] * 9, "top_by_depth_m": TOP} for s in serials},
                 "display": {"sites": sites, "outline": sites[:3] + sites[:1]}}
    return nhpt.analyze(scene, skeleton, apparatus, review or {}, rules)


def whole_test(first=3.0, gap=2.0, order=ORDER, out_order=ORDER):
    placing = [(first + gap * n, "insert", hole) for n, hole in enumerate(order)]
    turn = placing[-1][0] + gap
    return placing + [(turn + gap * n, "remove", hole) for n, hole in enumerate(out_order)]


def test_a_complete_test_is_read_from_first_touch_to_last_peg_in_the_dish(monkeypatch):
    events = whole_test()
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0))
    assert [(e.kind, e.site) for e in result.events] == [(kind, hole) for _, kind, hole in events]
    assert all(e.confidence == CONFIRMED and e.hand == "right" and not e.flags for e in result.events)
    for found, (t, _, _) in zip(result.events, events):
        # Hidden while the hand is at the hole, and not seen for sure until the
        # hand is out of reach again, which takes it up to half a second more.
        assert found.earliest <= t <= found.latest and found.latest - found.earliest <= 2 * HANDLING_S + 0.6
        # An insertion is timed by the fingers letting go, which the scripted hand
        # does HANDLING_S after the hole changes, moving off slowly at times.
        assert abs(found.time - t) <= HANDLING_S + 0.25
    assert result.trial.status == "completed" and result.trial.progress == "9 placed, 9 taken out"
    assert result.trial.start == pytest.approx(events[0][0] - 1.0, abs=0.11)  # the reach for the first peg
    assert result.trial.end == pytest.approx(events[-1][0] + 1.0, abs=0.11)  # the last peg reaching the dish
    assert result.trial.start_span[0] <= result.trial.start <= result.trial.start_span[1]
    assert result.trial.end_span[0] <= result.trial.end <= result.trial.end_span[1]
    assert result.outcome.status == MEASURED and result.outcome.value == pytest.approx(result.trial.end - result.trial.start, abs=0.01)
    assert result.counts["pegs_placed"].value == 9 and result.counts["pegs_placed"].status == MEASURED
    assert result.counts["pegs_removed"].value == 9
    assert result.counts["time_placing_s"].value == pytest.approx(events[8][0] - result.trial.start, abs=HANDLING_S + 0.25)
    assert result.counts["time_placing_s"].status == MEASURED
    assert result.working_hand == "right" and result.working_hand_index == 0 and result.notes == []
    assert len(result.attempts) == 1 and result.attempts[0]["status"] == "completed"
    assert np.allclose(result.apparatus["dish"]["center"][:2], DISH, atol=0.01)
    assert len(result.apparatus["display"]["dish"]) == 25 and "outline" in result.apparatus["display"]


def test_the_test_starts_with_the_first_peg_touched_even_if_it_is_put_back(monkeypatch):
    events = whole_test(first=10.0)
    # The first peg is touched at 3 s and carried to hole 4, but not put in (5 s);
    # it is dropped back into the dish at 7 s. The first peg to go in is fetched
    # at 9 s, without the hand having left the dish.
    low, high = TOP + 0.005, 0.10
    detour = [(2.85, *DISH, high), (3.0, *DISH, low), (3.15, *DISH, high), (5.0, *HOLES[4], TOP + 0.06),
              (6.85, *DISH, high), (7.0, *DISH, low), (7.15, *DISH, high)]
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, detour=detour))
    assert result.trial.status == "completed" and len(result.events) == 18
    # The test began with one of the two times at the pegs; which, the cameras
    # cannot decide. The first is taken, the span holds both, and the score is
    # marked as not to be relied on until someone has looked.
    assert result.trial.start == pytest.approx(3.0, abs=0.11) and result.trial.start_span[1] == pytest.approx(9.0, abs=0.2)
    assert result.outcome.status == UNRELIABLE and result.outcome.value == pytest.approx(result.trial.end - result.trial.start, abs=0.01)
    reason = result.outcome.reasons[0]
    assert "went to the pegs 2 times" in reason and result.notes == []
    assert result.checks == [f"{reason} Please check that the test had begun then."]
    assert result.counts["time_placing_s"].status == UNRELIABLE
    assert result.counts["time_placing_s"].value == pytest.approx(events[8][0] - result.trial.start, abs=HANDLING_S + 0.25)
    # Cut short, the test has no time to attach the reason to: only the check says it.
    cut_short = analyze(monkeypatch, *script(events[:13], events[12][0] + 2.5, detour=detour, stays_at=2))
    assert cut_short.outcome.value is None and cut_short.notes == [] and cut_short.checks == result.checks


def test_a_hand_tracked_as_another_until_it_is_at_the_board_still_gives_a_start(monkeypatch):
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    working = skeleton.hands[0]
    # Until it is on its way from the dish to the first hole, the working hand is
    # tracked as a hand of its own, and the track that has it from then on was
    # on the other hand, which rests on the table.
    late = skeleton.time >= events[0][0] - 0.6
    resting = hand_track(skeleton.time, [(0.0, *REST, 0.0), (skeleton.time[-1], *REST, 0.0)])
    main = Hand3D("right", {}, np.where(late[:, None, None], working.xyz, resting.xyz), working.error_mm, working.state, working.occluded)
    piece = Hand3D("right", {}, np.where(late[:, None, None], np.nan, working.xyz), working.error_mm,
                   np.where(late[:, None], 0, working.state).astype(np.uint8), working.occluded)
    skeleton.hands[:] = [main, piece]
    result = analyze(monkeypatch, observations, skeleton)
    assert result.working_hand_index == 0 and all(e.evidence["hand_index"] == 0 for e in result.events)
    assert result.trial.start == pytest.approx(events[0][0] - 1.0, abs=0.11)  # the reach for the first peg, seen on the other track
    assert result.outcome.status == UNRELIABLE and "not followed back to the dish" in result.outcome.reasons[0]


def test_the_rules_a_clinic_can_set_do_not_concern_this_test(monkeypatch):
    events = whole_test()
    plain = analyze(monkeypatch, *script(events, events[-1][0] + 4.0))
    ruled = analyze(monkeypatch, *script(events, events[-1][0] + 4.0), rules={"bbt_seconds": 30.0, "fdt_time_limit_s": 60.0})
    assert ruled.to_dict() == plain.to_dict()


def test_the_working_hand_is_the_one_that_did_the_scored_attempt(monkeypatch):
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    # A second hand lies still beside the board throughout; it is listed first.
    resting = hand_track(skeleton.time, [(0.0, *REST, 0.02), (skeleton.time[-1], *REST, 0.02)], side="left")
    skeleton.hands.insert(0, resting)
    result = analyze(monkeypatch, observations, skeleton)
    assert result.working_hand_index == 1 and result.working_hand == "right"
    assert result.outcome.status == MEASURED and all(e.evidence["hand_index"] == 1 for e in result.events)
    # With no hand tracked at the holes there is none to name.
    assert analyze(monkeypatch, *script(events, events[-1][0] + 4.0, hands=False)).working_hand_index is None


def test_a_hand_recognized_as_both_sides_is_said_with_the_score(monkeypatch):
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    # Once the ninth peg is in, the hand is tracked as another one, recognized as
    # a left hand: a second person taking the pegs out, or the tracking's mistake.
    hand = skeleton.hands[0]
    late = skeleton.time >= events[8][0] + 0.6
    first = Hand3D("right", {}, np.where(late[:, None, None], np.nan, hand.xyz), hand.error_mm, np.where(late[:, None], 0, hand.state).astype(np.uint8), hand.occluded)
    second = Hand3D("left", {}, np.where(late[:, None, None], hand.xyz, np.nan), hand.error_mm, np.where(late[:, None], hand.state, 0).astype(np.uint8), hand.occluded)
    skeleton.hands[:] = [first, second]
    result = analyze(monkeypatch, observations, skeleton)
    assert result.trial.status == "completed" and result.outcome.value is not None and result.outcome.status == ESTIMATED
    seen = ("The hand at the pegs was recognized as a left hand at 9 peg events and as a right hand at 9 peg events. "
            "Either two hands took part or the tracking mixed them up.")
    assert result.outcome.reasons == [seen] and result.checks == [f"{seen} Please check in the video."] and result.notes == []
    # Without a score to attach it to, only the check says it.
    observations, skeleton = script(events[:13], events[12][0] + 2.5, stays_at=2)
    hand = skeleton.hands[0]
    late = skeleton.time >= events[8][0] + 0.6
    skeleton.hands[:] = [Hand3D("right", {}, np.where(late[:, None, None], np.nan, hand.xyz), hand.error_mm,
                                np.where(late[:, None], 0, hand.state).astype(np.uint8), hand.occluded),
                         Hand3D("left", {}, np.where(late[:, None, None], hand.xyz, np.nan), hand.error_mm,
                                np.where(late[:, None], hand.state, 0).astype(np.uint8), hand.occluded)]
    cut_short = analyze(monkeypatch, observations, skeleton)
    assert cut_short.outcome.value is None and cut_short.notes == []
    assert cut_short.checks == ["The hand at the pegs was recognized as a left hand at 4 peg events and as a right hand at 9 peg events. "
                                "Either two hands took part or the tracking mixed them up. Please check in the video."]


def test_the_timeline_shows_every_hole_including_when_it_could_not_be_read(monkeypatch):
    events = whole_test()
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0))
    lane = result.site_states[6]  # the first hole filled and the first emptied
    assert [state for _, _, state in lane] == ["empty", "cannot tell", "filled", "cannot tell", "empty"]
    assert lane[0][0] == 0.0 and lane[-1][1] == pytest.approx(events[-1][0] + 3.9)
    assert all(a[1] == b[0] for a, b in zip(lane[:-1], lane[1:]))


def test_pegs_may_go_in_and_out_in_any_order_and_any_tempo(monkeypatch):
    slow = [(4.0, "insert", 4), (15.0, "insert", 0), (19.0, "remove", 4), (31.0, "insert", 8), (36.0, "insert", 4)]
    result = analyze(monkeypatch, *script(slow, 45.0))
    assert [(e.kind, e.site) for e in result.events] == [(kind, hole) for _, kind, hole in slow]
    # Three holes held a peg, and all three hold one at the end: the peg taken
    # out of hole 5 was put back. Holes are counted, not events.
    assert result.trial.status == "stopped early" and result.trial.progress == "3 placed, 0 taken out"
    assert result.outcome.status == UNAVAILABLE and "3 placed, 0 taken out" in result.outcome.reasons[0]
    assert result.counts["pegs_placed"].value == 3 and result.counts["pegs_removed"].value == 0
    assert result.counts["time_placing_s"].status == UNAVAILABLE


def test_a_recording_that_ends_mid_test_says_how_far_it_got(monkeypatch):
    events = whole_test()[:13]  # nine in, four out, and the hand gone on to the next peg
    result = analyze(monkeypatch, *script(events, events[-1][0] + 2.5, stays_at=2))
    assert result.trial.status == "recording ended" and result.trial.progress == "9 placed, 4 taken out when the recording ended"
    assert result.trial.end is None and result.outcome.value is None and result.outcome.status == UNAVAILABLE
    assert "9 placed, 4 taken out" in result.outcome.reasons[0]
    assert result.counts["pegs_placed"].value == 9 and result.counts["pegs_removed"].value == 4
    assert result.counts["time_placing_s"].status == MEASURED  # the placing half was completed and timed
    assert result.site_states[2][-1][2] == "cannot tell"  # the hole under the hand at the end


def test_what_happens_under_the_hand_as_the_recording_ends_is_not_counted(monkeypatch):
    events = whole_test()[:13]
    # The recording stops half a second after the fourth peg comes out, with the
    # hand still over its hole: that hole was never seen open.
    result = analyze(monkeypatch, *script(events, events[-1][0] + 0.5))
    assert result.trial.progress == "9 placed, 3 taken out when the recording ended"
    assert [(e.kind, e.site) for e in result.events] == [(kind, hole) for _, kind, hole in events[:12]]


def test_a_hand_lying_over_an_emptied_hole_after_the_test_does_not_move_its_end(monkeypatch):
    events = whole_test()
    # After the test the hand comes back to the board and lies over hole 1 for two seconds: the hole reads as filled
    # under it, and as open again once it is lifted.
    after = events[-1][0] + 6.0
    result = analyze(monkeypatch, *script(events + [(after, "insert", 0), (after + 2.0, "remove", 0)], after + 6.0))
    assert all(nhpt._stayed(e) for e in result.events[-2:]) and why_not(result.events[-2:]) == [nhpt.SAME_HOLE] * 2
    assert result.trial.status == "completed" and result.trial.end == pytest.approx(events[-1][0] + 1.0, abs=0.11)
    assert result.counts["pegs_removed"].value == 9 and result.counts["pegs_removed"].status == MEASURED


def test_a_recording_that_starts_mid_test_has_no_start(monkeypatch):
    events = [(t, kind, hole) for t, kind, hole in whole_test() if t > 12.0]
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, already_in=(6, 7, 8, 5, 2)))
    assert result.trial.start is None and result.trial.end is not None and result.trial.status == "completed"
    assert result.outcome.status == UNAVAILABLE
    assert result.outcome.reasons == ["5 of the holes held a peg when they were first read, so the start of the test was not seen."]
    assert result.counts["pegs_placed"].value == 9 and result.counts["pegs_placed"].status == ESTIMATED
    assert result.counts["pegs_placed"].reasons == ["5 stood in the board when their holes were first read."]
    assert result.notes == []  # said where the score would be, and not a second time
    # With the start entered by the clinician there is a score, and the note says what the score cannot.
    entered = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, already_in=(6, 7, 8, 5, 2)), review={"trial_start_s": 3.0})
    assert entered.outcome.value == pytest.approx(entered.trial.end - 3.0, abs=0.01)


def test_a_peg_that_stood_in_its_hole_throughout_was_not_taken_out(monkeypatch):
    events = [(t, kind, hole) for t, kind, hole in whole_test() if hole != 3]
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, already_in=(3,)))
    assert (result.trial.status, result.trial.progress) == ("stopped early", "9 placed, 8 taken out")
    assert result.counts["pegs_removed"].value == 8 and result.outcome.value is None


DEMONSTRATION = [(3.0, "insert", 4), (5.0, "insert", 5), (7.0, "remove", 4), (9.0, "remove", 5)]


def demonstration_and_trial(monkeypatch, review=None):
    """A demonstration with two pegs, then the whole test from 20 s on, read with what the clinician entered."""
    trial = whole_test(first=20.0)
    return analyze(monkeypatch, *script(DEMONSTRATION + trial, trial[-1][0] + 4.0), review=review), trial


def why_not(events):
    """Why each of the events is not counted: None for one that counts."""
    return [e.evidence.get("why_not_counted") for e in events]


def test_a_demonstration_before_the_trial_is_a_separate_attempt(monkeypatch):
    result, _ = demonstration_and_trial(monkeypatch)
    assert [(a["status"], a["progress"]) for a in result.attempts] == [("stopped early", "2 placed, 2 taken out"),
                                                                       ("completed", "9 placed, 9 taken out")]
    # The hand waits over the dish between the two: the first attempt ends and the
    # second starts in one and the same stay there.
    assert result.attempts[0]["end"] == pytest.approx(10.0, abs=0.11)
    assert result.trial.start == pytest.approx(19.0, abs=0.11) and result.outcome.status == MEASURED
    assert result.counts["pegs_placed"].value == 9
    # That the recording holds another attempt cannot change the score: a remark, not a note.
    assert result.remarks == ["The recording holds 2 attempts at the test; attempt 2 is the one reported."] and result.notes == []
    # The pegs of the demonstration are listed and say why they are not counted; their remarks are about the pegs only.
    # The app numbers the events that count, so the pegs of the scored attempt are numbered 1 to 9 going in and 1 to 9
    # coming out.
    shown, scored = result.events[:4], result.events[4:]
    assert all(e.evidence["counted"] is False and e.flags == [] for e in shown) and why_not(shown) == [nhpt.BEFORE_START] * 4
    assert all("counted" not in e.evidence and e.flags == [] for e in scored)
    assert [sum(e.kind == kind for e in scored) for kind in ("insert", "remove")] == [9, 9]


def test_a_hand_that_takes_the_first_peg_of_the_next_attempt_along_let_go_of_the_last_one_as_it_came_down(monkeypatch):
    trial = whole_test(first=20.0)
    events = DEMONSTRATION + trial
    observations, skeleton = script(events, trial[-1][0] + 4.0)
    # The last peg of the demonstration is put down on the pile at 10 s and the hand stays on it for 0.4 s; it then waits
    # over the dish and comes down again for the first peg of the test at 19 s, which it takes along. Its fingertips
    # come up from the pegs for the last time with that peg, not with the one it put down.
    visits = [(0.0, *REST, 0.05), (trial[-1][0] + 1.5, *REST, 0.05), (trial[-1][0] + 5.0, *REST, 0.05)]
    for t, kind, hole in events:
        at_dish = t - 1.0 if kind == "insert" else t + 1.0
        if t == DEMONSTRATION[-1][0]:
            visits += [(9.85, *DISH, 0.10), (10.0, *DISH, TOP + 0.005), (10.4, *DISH, TOP + 0.005), (10.6, *DISH, 0.10)]
        else:
            visits += [(at_dish - 0.15, *DISH, 0.10), (at_dish, *DISH, TOP + 0.005), (at_dish + 0.15, *DISH, 0.10)]
        visits += [(t - HANDLING_S, *HOLES[hole], TOP + 0.05), (t + HANDLING_S, *HOLES[hole], TOP + 0.05)]
    skeleton.hands[0] = hand_track(skeleton.time, visits)
    result = analyze(monkeypatch, observations, skeleton)
    assert result.attempts[0]["end"] == pytest.approx(10.0, abs=0.11)
    assert result.trial.start == pytest.approx(19.0, abs=0.11) and result.outcome.status == MEASURED


def test_the_clinician_s_start_and_end_take_in_what_lies_between_them(monkeypatch):
    # Both set around the demonstration: it is scored, and the pegs of the trial come after its end.
    first, trial = demonstration_and_trial(monkeypatch, {"trial_start_s": 1.5, "trial_end_s": 10.5})
    assert first.trial.progress == "2 placed, 2 taken out" and first.trial.start_source == first.trial.end_source == "clinician"
    assert first.outcome.value == pytest.approx(9.0) and first.outcome.status == ESTIMATED
    assert why_not(first.events[:4]) == [None] * 4 and why_not(first.events[4:]) == [nhpt.AFTER_END] * 18
    assert first.remarks == ["The recording holds 2 attempts at the test; the timed part set by the clinician takes in attempt 1."]
    # Both set around the demonstration and the trial: the pegs of both are scored, one put in and one taken out per hole.
    # The demonstration's pegs went into holes the trial filled again, so they are the same holes again.
    out = trial[-1][0]
    both, _ = demonstration_and_trial(monkeypatch, {"trial_start_s": 1.5, "trial_end_s": out + 1.5})
    assert (both.trial.start, both.trial.end, both.trial.status) == (1.5, out + 1.5, "completed")
    assert both.outcome.value == pytest.approx(out) and both.trial.progress == "9 placed, 9 taken out"
    assert why_not(both.events[:4]) == [nhpt.SAME_HOLE] * 4 and why_not(both.events[4:]) == [None] * 18
    assert both.counts["pegs_placed"].value == both.counts["pegs_removed"].value == 9
    # Only the trial's pegs count, but the time runs from the demonstration into the trial: a note, since that changes
    # what the time means.
    assert both.notes == ["The recording holds 2 attempts at the test; the timed part set by the clinician takes in attempts 1 and 2. "
                          "Its time runs from one attempt into the next, and only pegs of attempt 2 count in the score."]
    assert both.remarks == [] and len(both.attempts) == 2
    # Both set within the trial, before its last three pegs came out: those come after the end, and the test was not
    # seen through. The time is the clinician's.
    cut = trial[-3][0] - 0.5
    early, _ = demonstration_and_trial(monkeypatch, {"trial_start_s": 18.0, "trial_end_s": cut})
    assert early.trial.status == "stopped early" and early.trial.progress == "9 placed, 6 taken out"
    assert early.outcome.value == pytest.approx(cut - 18.0) and early.outcome.status == ESTIMATED
    assert why_not(early.events) == [nhpt.BEFORE_START] * 4 + [None] * 15 + [nhpt.AFTER_END] * 3
    assert early.counts["pegs_removed"].value == 6
    # Both set between the two, around no peg at all: the remark does not name an attempt the timed part does not take in.
    neither, _ = demonstration_and_trial(monkeypatch, {"trial_start_s": 12.0, "trial_end_s": 15.0})
    assert neither.trial.progress == "0 placed, 0 taken out" and why_not(neither.events) == [nhpt.BEFORE_START] * 4 + [nhpt.AFTER_END] * 18
    assert neither.remarks == ["The recording holds 2 attempts at the test; the timed part set by the clinician takes in none of them."]


def test_a_start_or_an_end_set_alone_is_completed_by_the_attempt_it_points_at(monkeypatch):
    out = whole_test(first=20.0)[-1][0]
    # A start between the demonstration and the trial: the end is the one found for the trial.
    start_only, _ = demonstration_and_trial(monkeypatch, {"trial_start_s": 15.0})
    assert start_only.trial.start == 15.0 and start_only.trial.end == pytest.approx(out + 1.0, abs=0.11)
    assert start_only.trial.end_source == "auto" and start_only.trial.status == "completed"
    assert why_not(start_only.events[:4]) == [nhpt.BEFORE_START] * 4 and why_not(start_only.events[4:]) == [None] * 18
    assert start_only.outcome.status == MEASURED and start_only.counts["pegs_placed"].value == 9
    # A start before the demonstration points at the first attempt going on after it, the demonstration, whose end
    # completes the timed part; the trial comes after that end.
    first, _ = demonstration_and_trial(monkeypatch, {"trial_start_s": 1.5})
    assert first.trial.start == 1.5 and first.trial.end == pytest.approx(10.0, abs=0.11) and first.trial.progress == "2 placed, 2 taken out"
    assert why_not(first.events[:4]) == [None] * 4 and why_not(first.events[4:]) == [nhpt.AFTER_END] * 18
    # An end after the trial: the start is the one found for the trial, and the demonstration lies before it.
    end_only, _ = demonstration_and_trial(monkeypatch, {"trial_end_s": out + 2.0})
    assert end_only.trial.start == pytest.approx(19.0, abs=0.11) and end_only.trial.start_source == "auto"
    assert end_only.outcome.value == pytest.approx(out + 2.0 - end_only.trial.start, abs=0.01)
    assert why_not(end_only.events[:4]) == [nhpt.BEFORE_START] * 4 and why_not(end_only.events[4:]) == [None] * 18
    # An end just after the demonstration: it is scored from its own start, and the trial comes after the end. Two pegs
    # in and out are not the test carried through, and with only one end set there is no time.
    demo_only, _ = demonstration_and_trial(monkeypatch, {"trial_end_s": 10.5})
    assert demo_only.trial.start == pytest.approx(2.0, abs=0.11) and demo_only.trial.progress == "2 placed, 2 taken out"
    assert demo_only.trial.status == "stopped early" and demo_only.outcome.value is None
    assert why_not(demo_only.events[:4]) == [None] * 4 and why_not(demo_only.events[4:]) == [nhpt.AFTER_END] * 18
    # The trial is under way once its first peg is in a hole: an end set after the hand first got down to the pegs for
    # it (19 s), but before that peg went in (20 s), still points at the demonstration.
    touched, _ = demonstration_and_trial(monkeypatch, {"trial_end_s": 19.5})
    assert touched.trial.start == pytest.approx(2.0, abs=0.11) and touched.trial.progress == "2 placed, 2 taken out"
    # An end or a start handed back as found points at the attempt it was found for.
    found, _ = demonstration_and_trial(monkeypatch)
    for review in ({"trial_end_s": found.attempts[0]["end"]}, {"trial_start_s": found.attempts[0]["start"]}):
        assert demonstration_and_trial(monkeypatch, review)[0].trial.progress == "2 placed, 2 taken out"
    for review in ({"trial_end_s": found.trial.end}, {"trial_start_s": found.trial.start}):
        assert demonstration_and_trial(monkeypatch, review)[0].trial.progress == "9 placed, 9 taken out"
    # A start set after the demonstration's last peg came out (9 s), while the hand was bringing it back to the dish
    # (10 s), points at the trial.
    returning, _ = demonstration_and_trial(monkeypatch, {"trial_start_s": 9.6})
    assert returning.trial.start == 9.6 and returning.trial.end == pytest.approx(out + 1.0, abs=0.11)
    assert returning.trial.progress == "9 placed, 9 taken out" and why_not(returning.events[4:]) == [None] * 18
    # One set while the demonstration's pegs were still going in and out points at the demonstration.
    during, _ = demonstration_and_trial(monkeypatch, {"trial_start_s": 6.0})
    assert during.trial.end == pytest.approx(10.0, abs=0.11) and why_not(during.events[4:]) == [nhpt.AFTER_END] * 18


def two_runs(first_run, second_run=None):
    """Two runs of the whole test, the second from 45 s on, with the hand waiting over the dish between them."""
    second_run = second_run or whole_test(first=45.0)
    return script(first_run + second_run, second_run[-1][0] + 4.0)


def test_an_end_set_alone_points_at_the_attempt_under_way_however_many_pegs_an_earlier_one_moved(monkeypatch):
    # Two runs, and the clinician stops the second after its sixth peg came out: by then the first run had moved more
    # pegs than the second. The timed part starts with the second.
    second_run = whole_test(first=45.0)
    end = second_run[14][0] + 0.5
    result = analyze(monkeypatch, *two_runs(whole_test(), second_run), review={"trial_end_s": end})
    assert result.trial.start == pytest.approx(44.0, abs=0.11) and result.trial.start_source == "auto"
    assert (result.trial.status, result.trial.progress) == ("stopped early", "9 placed, 6 taken out")
    assert why_not(result.events) == [nhpt.BEFORE_START] * 18 + [None] * 15 + [nhpt.AFTER_END] * 3
    assert result.remarks == ["The recording holds 2 attempts at the test; the timed part set by the clinician takes in attempt 2."]


def test_a_window_over_two_runs_that_both_count_is_a_note(monkeypatch):
    # Start and end set around both runs: the first run fills the board first, so its pegs put in count, and the
    # second run's pegs taken out are the last at each hole. The time runs over both runs.
    second_run = whole_test(first=45.0)
    review = {"trial_start_s": 1.5, "trial_end_s": second_run[-1][0] + 1.5}
    result = analyze(monkeypatch, *two_runs(whole_test(), second_run), review=review)
    assert result.trial.progress == "9 placed, 9 taken out" and result.outcome.value == pytest.approx(second_run[-1][0])
    assert why_not(result.events[:9]) == [None] * 9 and why_not(result.events[-9:]) == [None] * 9
    assert result.notes == ["The recording holds 2 attempts at the test; the timed part set by the clinician takes in attempts 1 and 2. "
                            "Pegs of attempts 1 and 2 count in the score, and its time runs from one attempt into the next."]
    assert result.remarks == []


def test_the_attempt_reported_is_the_last_carried_through(monkeypatch):
    events = whole_test()
    out = events[-1][0]
    # The hand rests after the test; then a peg is put into hole 1 and, once the hand has been back to the dish, taken
    # out again.
    fiddle = [(out + 6.0, "insert", 0), (out + 9.0, "remove", 0)]
    observations, skeleton = script(events + fiddle, out + 12.0, detour=[(out + 3.0, *REST, 0.05), (out + 7.5, *DISH, 0.10)])
    result = analyze(monkeypatch, observations, skeleton)
    assert [(a["status"], a["progress"]) for a in result.attempts] == [("completed", "9 placed, 9 taken out"), ("stopped early", "1 placed, 1 taken out")]
    assert result.trial.start == pytest.approx(events[0][0] - 1.0, abs=0.11) and result.trial.end == pytest.approx(out + 1.0, abs=0.11)
    assert result.outcome.status == MEASURED and why_not(result.events) == [None] * 18 + [nhpt.AFTER_END] * 2
    assert result.remarks == ["The recording holds 2 attempts at the test; attempt 1 is the one reported, the last in which all nine pegs "
                              "went in and came out."]
    # Two runs carried through: the last of them.
    result = analyze(monkeypatch, *two_runs(whole_test()))
    assert [a["status"] for a in result.attempts] == ["completed", "completed"] and result.trial.start == pytest.approx(44.0, abs=0.11)
    assert why_not(result.events) == [nhpt.BEFORE_START] * 18 + [None] * 18
    assert result.remarks == ["The recording holds 2 attempts at the test; all nine pegs went in and came out in attempts 1 and 2, "
                              "and the last of these, attempt 2, is the one reported."]
    # A run given up after five pegs, which are taken out again, and then the test carried through: the second.
    given_up = whole_test(order=ORDER[:5], out_order=ORDER[:5])
    result = analyze(monkeypatch, *two_runs(given_up))
    assert [a["progress"] for a in result.attempts] == ["5 placed, 5 taken out", "9 placed, 9 taken out"]
    assert result.trial.start == pytest.approx(44.0, abs=0.11) and result.outcome.status == MEASURED
    assert result.remarks == ["The recording holds 2 attempts at the test; attempt 2 is the one reported."]
    # Pegs that were in the board when the recording began count among the holes filled: the recording starts with
    # five in, the patient puts in the other four and takes all nine out, and then puts five in and out again.
    rest_of_test = [(t, kind, hole) for t, kind, hole in whole_test() if t > 12.0]
    practice = whole_test(first=60.0, order=ORDER[:5], out_order=ORDER[:5])
    result = analyze(monkeypatch, *script(rest_of_test + practice, practice[-1][0] + 4.0, already_in=(6, 7, 8, 5, 2)))
    assert [a["progress"] for a in result.attempts] == ["9 placed, 9 taken out", "5 placed, 5 taken out"]
    assert result.trial.progress == "9 placed, 9 taken out" and why_not(result.events[-10:]) == [nhpt.AFTER_END] * 10


def test_who_made_each_attempt_is_told_by_the_size_of_the_hands(monkeypatch):
    # An adult shows two pegs going in and out; then the child does the test. Two cameras measured both hands, the
    # adult's half as large again as the child's: two people's. The child's hand is the one at the holes most often.
    observations, skeleton = script(DEMONSTRATION + whole_test(first=20.0), whole_test(first=20.0)[-1][0] + 4.0)
    hand = skeleton.hands[0]
    later = (skeleton.time >= 15.0)[:, None]
    skeleton.hands[:] = [replace(hand, xyz=np.where(later[..., None], np.nan, hand.xyz), state=np.where(later, 0, hand.state).astype(np.uint8),
                                 size_m=0.12, size_samples=100),
                         replace(hand, xyz=np.where(later[..., None], hand.xyz, np.nan), state=np.where(later, hand.state, 0).astype(np.uint8),
                                 size_m=0.08, size_samples=100)]
    result = analyze(monkeypatch, observations, skeleton)
    assert [(a["progress"], a["by"]) for a in result.attempts] == [("2 placed, 2 taken out", "another person"), ("9 placed, 9 taken out", "patient")]
    # Measured by one camera, the hands cannot be distinguished.
    for track in skeleton.hands:
        track.size_m, track.size_samples = np.nan, 0
    assert [a["by"] for a in analyze(monkeypatch, observations, skeleton).attempts] == ["unknown"] * 2


CHILD_SPAN, ADULT_SPAN = 0.08, 0.12  # sizes of a young child's hand and of an adult's, as two cameras measure them


def two_people(skeleton, adult, child_span=CHILD_SPAN, adult_span=ADULT_SPAN, child_rests_at=None):
    """The scripted hand as two people's: the adult's (second) at the instants ``adult`` marks, the child's (first)
    at the others, each with its size as two cameras measured it. While the adult's hand works, the child's lies
    tracked at ``child_rests_at`` (x, y, z) if that is given, and is not tracked if not."""
    hand, theirs = skeleton.hands[0], adult[:, None]
    resting = np.nan if child_rests_at is None else np.asarray(child_rests_at)
    seen = 0 if child_rests_at is None else TWO_VIEWS
    skeleton.hands[:] = [replace(hand, xyz=np.where(theirs[..., None], resting, hand.xyz), state=np.where(theirs, seen, hand.state).astype(np.uint8),
                                 size_m=child_span, size_samples=100),
                         replace(hand, xyz=np.where(theirs[..., None], hand.xyz, np.nan), state=np.where(theirs, hand.state, 0).astype(np.uint8),
                                 size_m=adult_span, size_samples=100)]
    return skeleton


WHO = "Two people's hands worked at the board; the larger was taken as the patient's."


def test_the_patient_s_hand_is_the_one_that_did_the_attempt_reported(monkeypatch):
    # The child puts five pegs in and out, the adult then carries the whole test through, and the child puts six in and
    # out. The adult's attempt, the only one carried through, is reported, and its hand is taken to be the patient's;
    # the child's attempts are said to be another person's. Nothing settles which hand is the child's, so the clinician
    # is asked who did the test, and the time is an estimate.
    child, adult, again = (whole_test(order=ORDER[:5], out_order=ORDER[:5]), whole_test(first=40.0),
                           whole_test(first=90.0, order=ORDER[:6], out_order=ORDER[:6]))
    resting = [(t, *REST, 0.05) for t in (23.0, 37.0, 77.0, 87.0)]  # each hand rests between the attempts, and they change over then
    observations, skeleton = script(child + adult + again, again[-1][0] + 4.0, detour=resting)
    two_people(skeleton, (skeleton.time >= 35.0) & (skeleton.time < 85.0))
    result = analyze(monkeypatch, observations, skeleton)
    assert [(a["progress"], a["by"]) for a in result.attempts] == [("5 placed, 5 taken out", "another person"), ("9 placed, 9 taken out", "patient"),
                                                                   ("6 placed, 6 taken out", "another person")]
    assert result.trial.progress == "9 placed, 9 taken out" and result.working_hand_index == 1
    assert result.outcome.status == ESTIMATED and result.outcome.reasons == [WHO]
    assert result.checks == [f"{WHO} Please check who did the test."] and result.notes == []
    # The pegs counted and the time to place them are the same hand's, and as unsure.
    assert {key: (value.status, value.reasons) for key, value in result.counts.items()} == dict.fromkeys(result.counts, (ESTIMATED, [WHO]))


@pytest.mark.parametrize("sizes", ["adult and child", "not measured", "child alone"])
def test_an_adult_s_demonstration_longer_than_the_child_s_test_is_for_the_clinician_to_check(monkeypatch, sizes):
    # An adult carries the whole test through to show it; the child then puts five pegs in and takes them out. The
    # adult's run is the one reported. Where two cameras measured the two hands, the larger was taken for the patient's
    # while the smaller also worked at the board: who did the test is asked, and the time is an estimate. One camera
    # measures no size, and nothing is said; nor is anything where one hand did it all.
    shown, tried = whole_test(), whole_test(first=45.0, order=ORDER[:5], out_order=ORDER[:5])
    observations, skeleton = script(shown + tried, tried[-1][0] + 4.0, detour=[(40.5, *REST, 0.05), (43.0, *REST, 0.05)])
    if sizes == "child alone":
        skeleton.hands[0] = replace(skeleton.hands[0], size_m=CHILD_SPAN, size_samples=100)
    else:
        two_people(skeleton, skeleton.time < 42.0)
    if sizes == "not measured":
        for hand in skeleton.hands:
            hand.size_m, hand.size_samples = np.nan, 0
    result = analyze(monkeypatch, observations, skeleton)
    assert result.trial.progress == "9 placed, 9 taken out" and result.trial.end < 42.0
    asked = sizes == "adult and child"
    assert result.checks == ([f"{WHO} Please check who did the test."] if asked else [])
    assert (result.outcome.status, result.outcome.reasons) == ((ESTIMATED, [WHO]) if asked else (MEASURED, []))
    assert all((WHO in value.reasons) == asked for value in result.counts.values())
    assert [a["by"] for a in result.attempts] == {"adult and child": ["patient", "another person"], "not measured": ["unknown", "unknown"],
                                                  "child alone": ["patient", "patient"]}[sizes]


def test_a_peg_another_person_put_in_during_the_test_is_not_counted_and_said(monkeypatch):
    # The child does the test, but the fifth peg, into hole 3, is fetched and put in by an adult while the child's hand
    # lies 10 cm from that hole. Two cameras recognize the adult's hand by its size: that peg is not the child's, and without
    # it the test was not carried through.
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    two_people(skeleton, (skeleton.time > 9.6) & (skeleton.time < 11.6), child_rests_at=(HOLES[2, 0] - 0.10, HOLES[2, 1], 0.05))
    result = analyze(monkeypatch, observations, skeleton)
    helped = [e for e in result.events if e.kind == "insert" and e.site == 2]
    assert [e.evidence["hand_index"] for e in helped] == [1] and why_not(helped) == [BY_ANOTHER_PERSON]
    assert why_not([e for e in result.events if e not in helped]) == [None] * 17
    assert (result.trial.status, result.trial.progress) == ("stopped early", "8 placed, 9 taken out")
    # The score says why it has no time, and the note which hole another person's hand filled.
    assert result.outcome.value is None and result.outcome.reasons == ["The test was not seen through to its end: 8 placed, 9 taken out."]
    assert result.notes == ["Put in by another person's hand, plainly larger or smaller than the hand that did the test, and so not counted: "
                            "hole 3."]
    assert result.working_hand_index == 0 and result.attempts[0]["by"] == "patient" and result.checks == []
    # One camera measures no size: whose hand it was is not known, and the peg counts.
    for hand in skeleton.hands:
        hand.size_m, hand.size_samples = np.nan, 0
    unknown = analyze(monkeypatch, observations, skeleton)
    assert unknown.trial.status == "completed" and all(e.evidence.get("counted", True) for e in unknown.events) and unknown.notes == []


def test_an_attempt_carried_through_only_with_another_person_s_help_is_not_taken_for_the_patient_s(monkeypatch):
    # The child carries the whole test through, and then does it again, but in the second run the fifth peg, into hole 3,
    # is put in by an adult while the child's hand lies 10 cm from that hole. Without that peg the second run was not
    # carried through, so the first is reported, and the attempts and the remark say what the score rests on.
    second_run = whole_test(first=45.0)
    observations, skeleton = two_runs(whole_test(), second_run)
    two_people(skeleton, (skeleton.time > 51.6) & (skeleton.time < 53.6), child_rests_at=(HOLES[2, 0] - 0.10, HOLES[2, 1], 0.05))
    result = analyze(monkeypatch, observations, skeleton)
    assert [(a["status"], a["progress"], a["by"]) for a in result.attempts] == [("completed", "9 placed, 9 taken out", "patient"),
                                                                                ("stopped early", "8 placed, 9 taken out", "patient")]
    assert result.trial.start == pytest.approx(2.0, abs=0.11) and result.trial.progress == "9 placed, 9 taken out"
    assert result.outcome.value == pytest.approx(result.trial.end - result.trial.start, abs=0.01) and result.trial.end < 45.0
    assert why_not(result.events) == [None] * 18 + [nhpt.AFTER_END] * 18
    assert result.remarks == ["The recording holds 2 attempts at the test; attempt 1 is the one reported, the last in which all nine pegs "
                              "went in and came out."]
    assert result.notes == [] and result.checks == [] and result.working_hand_index == 0


def test_each_attempt_is_read_against_the_hand_that_did_most_of_it(monkeypatch):
    # An adult carries the whole test through twice to show it. The child then carries it through, and does it again,
    # but in that last run the fifth peg, into hole 3, is put in by the adult while the child's hand lies 10 cm from that
    # hole. The adult's hand was at the holes most often in the recording, but each attempt is read against the hand at
    # the holes most often in it: the child did not carry the last run through alone, and the child's run before it is
    # reported.
    runs = [whole_test(first=3.0 + 45.0 * n) for n in range(4)]
    observations, skeleton = script([event for run in runs for event in run], runs[-1][-1][0] + 4.0)
    fifth = runs[-1][4][0]
    two_people(skeleton, (skeleton.time < 87.0) | ((skeleton.time > fifth - 1.4) & (skeleton.time < fifth + 0.6)),
               child_rests_at=(HOLES[2, 0] - 0.10, HOLES[2, 1], 0.05))
    result = analyze(monkeypatch, observations, skeleton)
    assert [(a["progress"], a["by"]) for a in result.attempts] == [("9 placed, 9 taken out", "another person")] * 2 + [
        ("9 placed, 9 taken out", "patient"), ("8 placed, 9 taken out", "patient")]
    assert result.trial.start == pytest.approx(92.0, abs=0.11) and result.trial.progress == "9 placed, 9 taken out"
    assert why_not(result.events) == [nhpt.BEFORE_START] * 36 + [None] * 18 + [nhpt.AFTER_END] * 18
    assert result.remarks == ["The recording holds 4 attempts at the test; all nine pegs went in and came out in attempts 1, 2 and 3, and "
                              "the last of these, attempt 3, is the one reported."]
    assert result.working_hand_index == 0 and result.checks == [] and result.notes == []


def test_pegs_another_person_put_in_and_took_out_are_said_and_do_not_place_the_start(monkeypatch):
    # An adult puts the first peg into hole 7 and later takes the peg out of hole 3, while the child's hand lies at rest;
    # the child does the rest. Neither hole counts for the child, and the child's own pegs alone place the start: no
    # doubt about it is said that the adult's peg would raise.
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    two_people(skeleton, (skeleton.time < 3.6) | ((skeleton.time > 28.2) & (skeleton.time < 30.4)), child_rests_at=(*REST, 0.05))
    result = analyze(monkeypatch, observations, skeleton)
    helped = [e for e in result.events if (e.kind, e.site) in (("insert", 6), ("remove", 2))]
    assert why_not(helped) == [BY_ANOTHER_PERSON] * 2 and why_not([e for e in result.events if e not in helped]) == [None] * 16
    assert result.trial.progress == "8 placed, 8 taken out" and result.trial.start > 3.6
    assert result.outcome.reasons == ["The test was not seen through to its end: 8 placed, 8 taken out."]
    assert result.notes == ["Put in or taken out by another person's hand, plainly larger or smaller than the hand that did the test, "
                            "and so not counted: holes 3 and 7."]


def test_a_peg_put_in_while_the_child_s_hand_was_not_tracked_is_the_child_s(monkeypatch):
    # An adult's fingers rest on the board 3 cm beside hole 3 all through the child's test, and the child's hand is not
    # tracked while it puts the fifth peg in there. The adult's is the only hand seen at the hole, but nothing shows
    # that the child's was elsewhere: the peg counts, and the two sides seen at the pegs are for the clinician to check.
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    lost = ((skeleton.time > 10.4) & (skeleton.time < 12.0))[:, None]
    child = replace(skeleton.hands[0], xyz=np.where(lost[..., None], np.nan, skeleton.hands[0].xyz),
                    state=np.where(lost, 0, skeleton.hands[0].state).astype(np.uint8), size_m=CHILD_SPAN, size_samples=100)
    beside = (HOLES[2, 0], HOLES[2, 1] - 0.03, TOP)
    adult = replace(hand_track(skeleton.time, [(0.0, *beside), (skeleton.time[-1], *beside)], side="left"), size_m=ADULT_SPAN, size_samples=100)
    skeleton.hands[:] = [child, adult]
    result = analyze(monkeypatch, observations, skeleton)
    put_in = [e for e in result.events if e.kind == "insert" and e.site == 2]
    assert [e.evidence["hand_index"] for e in put_in] == [1] and why_not(put_in) == [None]
    assert result.trial.status == "completed" and result.outcome.value is not None
    assert result.checks == ["The hand at the pegs was recognized as a left hand at 1 peg event and as a right hand at 17 peg events. "
                             "Either two hands took part or the tracking mixed them up. Please check in the video."]
    assert result.notes == [] and result.attempts[0]["by"] == "patient"


def test_a_peg_another_person_steadies_while_the_child_puts_it_in_is_the_child_s(monkeypatch):
    # An adult's fingers come to the fifth peg as the child puts it into hole 3, nearer to it than the child's, which are
    # 2 cm above the top of the tallest peg: the hand nearest to a peg need not be the one that moved it, and the
    # child's hand was within reach.
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    at_hole = (skeleton.time > 10.5) & (skeleton.time < 11.5)
    hand = skeleton.hands[0]
    child = replace(hand, xyz=np.where(at_hole[:, None, None], hand.xyz + [0.0, 0.0, 0.01], hand.xyz), size_m=CHILD_SPAN, size_samples=100)
    adult = replace(hand, xyz=np.where(at_hole[:, None, None], hand.xyz - [0.0, 0.0, 0.01], np.nan),
                    state=np.where(at_hole[:, None], hand.state, 0).astype(np.uint8), size_m=ADULT_SPAN, size_samples=100)
    skeleton.hands[:] = [child, adult]
    result = analyze(monkeypatch, observations, skeleton)
    steadied = [e for e in result.events if e.kind == "insert" and e.site == 2]
    assert [e.evidence["hand_index"] for e in steadied] == [1] and why_not(steadied) == [None]
    assert result.trial.status == "completed" and result.outcome.value is not None and result.notes == []


def test_another_person_s_pegs_in_the_clinician_s_timed_part_are_not_counted(monkeypatch):
    # An adult shows two pegs going in and out, the child then does the test, and the clinician's start and end take in
    # both. The adult's pegs are not the child's: the child's alone count, and the time still runs over both attempts.
    trial = whole_test(first=20.0)
    observations, skeleton = script(DEMONSTRATION + trial, trial[-1][0] + 4.0)
    two_people(skeleton, skeleton.time < 15.0, child_rests_at=(*REST, 0.05))
    result = analyze(monkeypatch, observations, skeleton, review={"trial_start_s": 1.5, "trial_end_s": trial[-1][0] + 1.5})
    assert why_not(result.events[:4]) == [BY_ANOTHER_PERSON] * 4 and why_not(result.events[4:]) == [None] * 18
    assert result.trial.progress == "9 placed, 9 taken out" and result.working_hand_index == 0
    assert [a["by"] for a in result.attempts] == ["another person", "patient"]
    assert result.notes == ["The recording holds 2 attempts at the test; the timed part set by the clinician takes in attempts 1 and 2. "
                            "Its time runs from one attempt into the next, and only pegs of attempt 2 count in the score."]


def test_the_timed_part_the_clinician_set_is_the_patient_s_also_where_it_ends_in_another_person_s_attempt(monkeypatch):
    # The child does the test, an adult then shows two pegs going in and out, and the clinician's start and end take in
    # both. The attempt reported, which stands for the timed part, is the child's; the adult's pegs do not count.
    trial = whole_test()
    shown = [(t + 42.0, kind, hole) for t, kind, hole in DEMONSTRATION]
    observations, skeleton = script(trial + shown, shown[-1][0] + 4.0)
    two_people(skeleton, skeleton.time > 41.0, child_rests_at=(*REST, 0.05))
    result = analyze(monkeypatch, observations, skeleton, review={"trial_start_s": 1.5, "trial_end_s": shown[-1][0] + 1.5})
    assert why_not(result.events[:18]) == [None] * 18 and why_not(result.events[18:]) == [BY_ANOTHER_PERSON] * 4
    reported = [a for a in result.attempts if (a["start"], a["end"]) == (result.trial.start, result.trial.end)]
    assert len(reported) == 1 and reported[0]["by"] == "patient" and result.working_hand_index == 0


def test_without_an_attempt_carried_through_the_one_that_got_furthest_is_reported(monkeypatch):
    # Six pegs in and out, then one peg in and out after the hand has been back to the dish.
    six = whole_test(order=ORDER[:6], out_order=ORDER[:6])
    out = six[-1][0]
    fiddle = [(out + 6.0, "insert", 0), (out + 9.0, "remove", 0)]
    result = analyze(monkeypatch, *script(six + fiddle, out + 12.0, detour=[(out + 7.5, *DISH, 0.10)]))
    assert [a["progress"] for a in result.attempts] == ["6 placed, 6 taken out", "1 placed, 1 taken out"]
    assert result.trial.progress == "6 placed, 6 taken out" and why_not(result.events[-2:]) == [nhpt.AFTER_END] * 2
    assert result.remarks == ["The recording holds 2 attempts at the test; in none of them did all nine pegs go in and come out, and "
                              "attempt 1, which got furthest (6 placed, 6 taken out), is the one reported."]
    # Of two that got as far, the later.
    result = analyze(monkeypatch, *two_runs(six, whole_test(first=45.0, order=ORDER[3:], out_order=ORDER[3:])))
    assert [a["progress"] for a in result.attempts] == ["6 placed, 6 taken out"] * 2
    assert result.trial.start == pytest.approx(44.0, abs=0.11) and result.remarks == ["The recording holds 2 attempts at the test; attempt 2 is the one reported."]
    # Holes filled count before holes emptied again: all nine in and three out, when the recording ends, got further
    # than six in and out.
    cut = whole_test(first=45.0)[:12]
    result = analyze(monkeypatch, *script(six + cut, cut[-1][0] + 2.5, stays_at=ORDER[3]))
    assert [a["progress"] for a in result.attempts] == ["6 placed, 6 taken out", "9 placed, 3 taken out when the recording ended"]
    assert result.trial.start == pytest.approx(44.0, abs=0.11) and why_not(result.events[:12]) == [nhpt.BEFORE_START] * 12


def test_a_start_set_alone_leaves_a_later_attempt_after_the_end(monkeypatch):
    # After the test a peg is put into hole 1 and, once the hand has been back to the dish, taken out again.
    events = whole_test()
    after = events[-1][0] + 6.0
    observations, skeleton = script(events + [(after, "insert", 0), (after + 3.0, "remove", 0)], after + 6.0, detour=[(after + 1.5, *DISH, 0.10)])
    result = analyze(monkeypatch, observations, skeleton, review={"trial_start_s": events[0][0] - 1.5})
    assert len(result.attempts) == 2 and result.trial.end == pytest.approx(events[-1][0] + 1.0, abs=0.11)
    assert result.trial.status == "completed" and why_not(result.events) == [None] * 18 + [nhpt.AFTER_END] * 2
    assert result.remarks == ["The recording holds 2 attempts at the test; the timed part set by the clinician takes in attempt 1."]


def test_a_start_set_after_the_first_peg_went_in_leaves_that_peg_out(monkeypatch):
    events = whole_test()
    # Set a moment after the fingers let go of the first peg.
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0), review={"trial_start_s": events[0][0] + HANDLING_S + 0.4})
    assert why_not(result.events) == [nhpt.BEFORE_START] + [None] * 17
    # Its peg is taken out in the timed part, and the progress reports the same pegs as the counts.
    assert (result.trial.status, result.trial.progress) == ("stopped early", "8 placed, 9 taken out")
    assert (result.counts["pegs_placed"].value, result.counts["pegs_removed"].value) == (8, 9) and result.outcome.value is None


def test_an_end_set_while_the_hand_is_still_at_work_when_the_recording_stops_ends_the_test_there(monkeypatch):
    events = whole_test()[:-2]
    result = analyze(monkeypatch, *script(events, events[-1][0] + 1.0, stays_at=events[-1][2]), review={"trial_end_s": events[-2][0] + 0.5})
    assert (result.trial.status, result.trial.progress) == ("stopped early", "9 placed, 6 taken out")
    assert why_not(result.events[-1:]) == [nhpt.AFTER_END]


def test_a_last_peg_let_go_at_the_edge_of_the_dish_ends_the_test(monkeypatch):
    events = whole_test()
    # The hand takes the last peg 3 cm to the side of where it turned for the others: not over the dish as those turns
    # place it, but well short of the half-way mark to the board.
    edge = DISH + np.array([0.03, 0.0])
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, last_back_to=edge))
    assert result.apparatus["dish"]["radius_m"] < 0.03 < 0.5 * np.linalg.norm(HOLES - DISH, axis=1).min()
    assert result.trial.status == "completed" and result.trial.end == pytest.approx(events[-1][0] + 1.0, abs=0.11)
    # That the peg was let go there is an assumption, and the time says so.
    assert result.outcome.status == ESTIMATED and result.notes == []
    assert result.outcome.reasons == ["The hand came only to the edge of the dish with the last peg, and the peg is taken to have been let go there."]


def test_a_first_peg_taken_at_the_edge_of_the_dish_starts_the_test(monkeypatch):
    events = whole_test()
    edge = DISH + np.array([0.03, 0.0])
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, first_from=edge))
    assert result.apparatus["dish"]["radius_m"] < 0.03
    assert result.trial.status == "completed" and result.trial.start == pytest.approx(events[0][0] - 1.0, abs=0.11)
    assert result.outcome.status == ESTIMATED and result.notes == []
    assert result.outcome.reasons == ["The hand came only to the edge of the dish for the first peg, and the first touch is taken from its stay there."]
    # The placing half is timed from the same start, and is as sure as it.
    assert result.counts["time_placing_s"].status == ESTIMATED


def with_dish_reaching(monkeypatch, change_m):
    """Have the dish found reach ``change_m`` farther from its middle than the turns of the hand put it."""
    found = nhpt.find_dish
    monkeypatch.setattr(nhpt, "find_dish", lambda *args: {**found(*args), "radius": found(*args)["radius"] + change_m})


def test_the_first_touch_does_not_move_with_how_far_the_dish_is_taken_to_reach(monkeypatch):
    events = whole_test()
    # For the first peg the fingertips get down to the pegs 14 mm from where the hand turns for the others, beyond the
    # reach of the dish as those turns put it (11 mm), rise and come down again over the middle of the dish.
    beside, between = DISH + np.array([0.014, 0.0]), DISH + np.array([0.007, 0.0])
    reach = [(1.4, *beside, 0.10), (1.5, *beside, TOP + 0.005), (1.7, *beside, TOP + 0.005), (1.8, *between, 0.07)]
    starts = []
    for change in (-nhpt.DISH_MARGIN_M, 0.0, nhpt.DISH_MARGIN_M):
        with monkeypatch.context() as patched:
            with_dish_reaching(patched, change)
            result = analyze(patched, *script(events, events[-1][0] + 4.0, detour=reach))
        assert result.apparatus["dish"]["radius_m"] == pytest.approx(2 * RADIUS + change, abs=0.001)
        assert not any("How far the dish reaches" in reason for reason in result.outcome.reasons)
        starts.append(result.trial.start)
    assert starts == [pytest.approx(1.5, abs=0.04)] * 3


def test_a_hand_waiting_low_beside_the_dish_is_not_at_the_pegs(monkeypatch):
    events = whole_test(first=5.0)

    def waiting(distance):
        """The hand lies on the table, as low as the pegs, ``distance`` from the middle of the dish (inside the half-way
        mark to the board, 58 mm) from 0.5 s to 3 s, lifts, and fetches the first peg at 4 s."""
        beside = DISH + np.array([distance, 0.0])
        rest = [(0.5, *beside, TOP + 0.005), (3.0, *beside, TOP + 0.005), (3.2, *beside, 0.09)]
        return analyze(monkeypatch, *script(events, events[-1][0] + 4.0, detour=rest))

    # 40 mm from the middle: 29 mm beyond the reach of the dish (11 mm), where no peg lies.
    far = waiting(0.04)
    assert far.trial.start == pytest.approx(4.0, abs=0.11) and far.trial.start_span[0] == far.trial.start
    assert far.outcome.status == MEASURED and far.outcome.reasons == []
    # 30 mm from the middle, the hand lies within reach of the pegs of a dish taken 5 mm larger: the start is the same,
    # and the score says that it rests on how far the dish is taken to reach.
    near = waiting(0.03)
    assert near.trial.start == pytest.approx(4.0, abs=0.11) and near.outcome.status == ESTIMATED
    assert near.outcome.reasons == ["How far the dish reaches is known only from where the hand turned for pegs; with the dish taken 5 mm "
                                    "smaller or larger, the start of the test would come 3.5 s earlier. So when the hand first got down "
                                    "to the pegs is uncertain."]
    assert near.counts["time_placing_s"].status == ESTIMATED


def last_return_to(events, duration, *places):
    """Readings and a hand for ``events`` as ``script`` makes them, except that the hand brings the last peg back by way
    of ``places`` (time after the last peg came out, x, y, z) and then goes to rest."""
    out = events[-1][0]
    observations, skeleton = script(events, duration)
    visits = [(0.0, *REST, 0.05)]
    for t, kind, hole in events:
        at_dish = t - 1.0 if kind == "insert" else t + 1.0
        if t != out:
            visits += [(at_dish - 0.15, *DISH, 0.10), (at_dish, *DISH, TOP + 0.005), (at_dish + 0.15, *DISH, 0.10)]
        visits += [(t - HANDLING_S, *HOLES[hole], TOP + 0.05), (t + HANDLING_S, *HOLES[hole], TOP + 0.05)]
    visits += [(out + after, x, y, z) for after, x, y, z in places]
    skeleton.hands[0] = hand_track(skeleton.time, visits + [(out + 3.5, *REST, 0.05), (duration + 1.0, *REST, 0.05)])
    return observations, skeleton


def test_an_end_that_moves_with_how_far_the_dish_is_taken_to_reach_is_an_estimate(monkeypatch):
    events = whole_test()
    out = events[-1][0]
    # The last peg is brought to 9.5 mm from where the hand turned for the others, inside the reach of the dish as those
    # turns put it (11 mm) but not 5 mm short of it. The hand stops there 6 cm over the pile, five pegs' thickness above
    # where the fingertips got down to the pegs on the trips for them, holds still for a second, moves over the middle
    # of the dish and goes.
    near_edge = DISH + np.array([0.0095, 0.0])
    observations, skeleton = last_return_to(events, out + 6.0, (0.85, *near_edge, 0.13), (1.0, *near_edge, TOP + 0.06),
                                            (2.0, *near_edge, TOP + 0.06), (2.3, *DISH, TOP + 0.06), (2.6, *DISH, 0.10))
    result = analyze(monkeypatch, observations, skeleton)
    # When the peg was let go from up there is unknown, and the end is taken as the hand came down.
    assert result.trial.status == "completed" and result.trial.end == pytest.approx(out + 1.0, abs=0.11)
    # Taken 5 mm smaller, the dish has the hand over it only from 2.2 s on, and the test would end then. That is said
    # with what else is known of the end: the hand stayed over the dish, above the pegs.
    assert result.outcome.status == ESTIMATED
    stayed, moves = result.outcome.reasons
    assert stayed == ("After bringing the last peg, the hand stayed over the dish for 1.7 s. When it let go of the peg cannot be "
                      "told: the fingertips stayed above the other pegs, where a peg can be held or let fall at any moment. The peg "
                      "is taken to have been let go as the hand came down, at the start of that time.")
    assert moves == ("How far the dish reaches is known only from where the hand turned for pegs; with the dish taken 5 mm smaller "
                     "or larger, the end of the test would come 1.2 s later. So when the hand brought the last peg to the dish is uncertain.")
    assert result.counts["time_placing_s"].status == MEASURED  # the start is not touched by it
    # An end set by the clinician does not move with the dish.
    entered = analyze(monkeypatch, observations, skeleton, review={"trial_end_s": out + 1.5})
    assert not any("How far the dish reaches" in reason for reason in entered.outcome.reasons)


def test_a_last_peg_put_down_among_the_others_is_let_go_as_the_fingertips_come_up(monkeypatch):
    events = whole_test()
    out = events[-1][0]
    # The hand stops 2 cm over the pile at the edge of the dish for a second, moves over its middle, puts the peg down
    # there and stays on the pile for half a second before it lifts and goes.
    near_edge = DISH + np.array([0.009, 0.0])
    observations, skeleton = last_return_to(events, out + 6.0, (0.85, *near_edge, 0.10), (1.0, *near_edge, TOP + 0.025),
                                            (2.0, *near_edge, TOP + 0.025), (2.3, *DISH, TOP + 0.025), (2.4, *DISH, TOP + 0.005),
                                            (2.9, *DISH, TOP + 0.005), (3.1, *DISH, 0.10))
    ends = []
    for change in (-nhpt.DISH_MARGIN_M, 0.0, nhpt.DISH_MARGIN_M):
        with monkeypatch.context() as patched:
            with_dish_reaching(patched, change)
            result = analyze(patched, observations, skeleton)
        ends.append(result.trial.end)
        # The end is when the fingertips came up from the pile by a peg's thickness, however far the dish reaches.
        assert not any("How far the dish reaches" in reason for reason in result.outcome.reasons)
    assert ends == [pytest.approx(out + 2.9, abs=0.11)] * 3
    assert result.trial.end_span == (pytest.approx(out + 0.9, abs=0.11), pytest.approx(out + 3.2, abs=0.11))
    # Nearly two seconds after the hand came down: the peg may have been let go before, and the score says so.
    assert result.outcome.status == ESTIMATED
    assert result.outcome.reasons == ["After bringing the last peg, the hand stayed down at the pegs for 1.9 s. The peg is taken to have been "
                                      "let go as the fingertips came up from them, at the end of that time; the cameras cannot tell "
                                      "whether it was let go earlier."]


def test_a_hand_that_pauses_above_the_pile_and_then_lowers_the_last_peg_onto_it_lets_go_as_it_comes_up(monkeypatch):
    events = whole_test()
    out = events[-1][0]
    # The hand comes down fast to 4.5 cm over the pile, nearly four pegs' thickness above where it then puts the peg, waits
    # there for 0.4 s, lowers the peg onto the pile over 0.4 s, stays on it for 0.3 s, then lifts and goes. It stopped
    # coming down where it waited, but it never rose away from the pegs.
    observations, skeleton = last_return_to(events, out + 6.0, (0.85, *DISH, 0.12), (0.95, *DISH, TOP + 0.05), (1.35, *DISH, TOP + 0.05),
                                            (1.75, *DISH, TOP + 0.009), (2.05, *DISH, TOP + 0.009), (2.2, *DISH, 0.12))
    result = analyze(monkeypatch, observations, skeleton)
    assert result.trial.end == pytest.approx(out + 2.05, abs=0.11)
    assert len(result.outcome.reasons) == 1 and "stayed down at the pegs for 1.0 s" in result.outcome.reasons[0]


def test_where_the_hand_stays_and_how_it_goes_tell_when_it_let_go_of_the_last_peg(monkeypatch):
    events = whole_test()
    out = events[-1][0]

    def ended(*places, lost_from=None):
        observations, skeleton = last_return_to(events, out + 6.0, *places)
        if lost_from is not None:
            gone = skeleton.time >= out + lost_from
            skeleton.hands[0].xyz[gone] = np.nan
            skeleton.hands[0].state[gone] = 0
        result = analyze(monkeypatch, observations, skeleton)
        return result.trial.end - out, result.outcome.reasons

    # Three pegs' thickness above where the fingertips got down to the pegs earlier, it put the peg down there.
    end, _ = ended((0.85, *DISH, 0.12), (1.0, *DISH, TOP + 0.038), (1.5, *DISH, TOP + 0.038), (1.65, *DISH, 0.12))
    assert end == pytest.approx(1.5, abs=0.11)
    # A hand that slides off the pile and out of the dish without coming up let go by the time it left.
    end, _ = ended((0.85, *DISH, 0.10), (1.0, *DISH, TOP + 0.005), (1.5, *DISH, TOP + 0.005), (1.9, *(DISH + [0.0, 0.08]), TOP + 0.005),
                   (2.1, *(DISH + [0.0, 0.08]), 0.10))
    assert end == pytest.approx(1.75, abs=0.11)
    # One lost from sight while still on the pile did not show when it let go.
    end, reasons = ended((0.85, *DISH, 0.10), (1.0, *DISH, TOP + 0.005), (2.5, *DISH, TOP + 0.005), lost_from=1.75)
    assert end == pytest.approx(1.0, abs=0.11) and "the hand was lost from sight before its fingertips came up" in reasons[0]


def test_a_moment_that_moves_by_exactly_the_tolerance_is_uncertain_whatever_the_arithmetic():
    # Moments are reported to the millisecond and compared as reported. From 1.518 s to 2.018 s is half a second, which
    # the subtraction of the two binary numbers puts a hair under; from 67.049 s to 67.549 s it puts it at exactly 0.5.
    assert 2.018 - 1.518 < nhpt.SCORE_TOLERANCE_S
    for found, moved in ((1.518, 2.018), (67.049, 67.549), (2.018, 1.518)):
        doubt = nhpt._dish_doubt("end", found, [moved, found])
        assert doubt is not None and f"would come 0.5 s {'later' if moved > found else 'earlier'}" in doubt
    # A millisecond less is within it.
    assert nhpt._dish_doubt("end", 1.518, [2.017, 1.518]) is None and nhpt._dish_doubt("start", 67.049, [67.548, 67.049]) is None


def test_a_start_that_a_smaller_dish_would_not_give_is_uncertain(monkeypatch):
    # The first peg is fetched 8 mm from where the hand turns for the others, by a piece of the hand's track that ends
    # on the way to the board; the track that has the hand from then on was on the other hand, resting on the table.
    # With the dish taken 5 mm smaller, no hand comes over it before the first peg goes in.
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0, first_from=DISH + np.array([0.008, 0.0]))
    working = skeleton.hands[0]
    late = skeleton.time >= events[0][0] - 0.6
    resting = hand_track(skeleton.time, [(0.0, *REST, 0.0), (skeleton.time[-1], *REST, 0.0)])
    skeleton.hands[:] = [Hand3D("right", {}, np.where(late[:, None, None], working.xyz, resting.xyz), working.error_mm, working.state, working.occluded),
                         Hand3D("right", {}, np.where(late[:, None, None], np.nan, working.xyz), working.error_mm,
                                np.where(late[:, None], 0, working.state).astype(np.uint8), working.occluded)]
    result = analyze(monkeypatch, observations, skeleton)
    assert result.trial.start == pytest.approx(events[0][0] - 1.0, abs=0.11) and result.outcome.status == UNRELIABLE
    chosen, moves = result.outcome.reasons
    assert moves == ("How far the dish reaches is known only from where the hand turned for pegs; with the dish taken 5 mm smaller or "
                     "larger, the start of the test would not be found. So when the hand first got down to the pegs is uncertain.")
    # The check asks about the choice the cameras could not make, in the words of the score's reason, and leaves out
    # what the score says besides.
    assert chosen.startswith("The hand that placed the first peg was not followed back to the dish.")
    assert result.checks == [f"{chosen} Please check that the test had begun then."] and result.notes == []
    # The time to place the pegs starts at the same moment, and says the same.
    assert result.counts["time_placing_s"].reasons == [chosen, moves]


def test_only_a_hand_that_took_part_in_the_attempt_ends_it_at_the_edge_of_the_dish(monkeypatch):
    demonstration = [(3.0, "insert", 4), (5.0, "insert", 5), (7.0, "remove", 4), (9.0, "remove", 5)]
    trial = whole_test(first=20.0)
    out, duration = trial[-1][0], trial[-1][0] + 8.0
    observations, skeleton = script(demonstration + trial, duration)
    # One hand shows how and rests; the other does the test, and goes to rest with the last peg instead of to the dish.
    # Then the hand that showed how comes down at the edge of the dish.
    edge = DISH + np.array([0.03, 0.0])
    showing = script(demonstration, duration, detour=[(10.6, *REST, 0.05), (out + 0.5, *REST, 0.05), (out + 0.85, *edge, 0.10),
                                                      (out + 1.0, *edge, TOP + 0.005), (out + 1.15, *edge, 0.10)])[1].hands[0]
    testing = script(trial, duration, detour=[(17.0, *REST, 0.05)], last_back_to=REST)[1].hands[0]
    skeleton.hands = [testing, showing]
    result = analyze(monkeypatch, observations, skeleton)
    assert len(result.attempts) == 2 and result.trial.start == pytest.approx(19.0, abs=0.11)
    assert result.trial.end is None and result.outcome.reasons == ["The hand was not seen bringing the last peg back to the dish."]


def test_the_clinician_s_start_end_and_hand_overrule_what_was_found(monkeypatch):
    events = whole_test()
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0), review={"trial_start_s": 1.25, "hand": "left"})
    assert result.trial.start == 1.25 and result.trial.start_source == "clinician" and result.trial.end_source == "auto"
    assert result.trial.start_span == (1.25, 1.25)
    assert result.outcome.value == pytest.approx(result.trial.end - 1.25, abs=0.01)
    assert result.working_hand == "left" and all(e.hand == "right" for e in result.events)
    # The hand was taken for a right one. The clinician's choice is final: it is neither asked about again nor held against
    # the score.
    assert result.notes == [] and result.checks == [] and (result.outcome.status, result.outcome.reasons) == (MEASURED, [])


def test_with_one_camera_nothing_is_confirmed(monkeypatch):
    events = whole_test()
    # The one camera is straight above the middle hole, whose peg must not be
    # taken to hide the others.
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, serials=("front",)), serials=("front",))
    assert len(result.events) == 18 and all(e.confidence == SINGLE for e in result.events)
    # The note and the counts use the same words, so where both are shown it appears once.
    assert result.counts["pegs_placed"].status == ESTIMATED and nhpt.ONE_CAMERA in result.counts["pegs_placed"].reasons
    assert nhpt.ONE_CAMERA in result.notes and nhpt.ONE_CAMERA not in result.outcome.reasons
    assert result.outcome.value is not None


def test_without_a_tracked_hand_the_pegs_are_still_counted_but_not_timed(monkeypatch):
    events = whole_test()
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, hands=False))
    assert [(e.kind, e.site) for e in result.events] == [(kind, hole) for _, kind, hole in events]
    assert all(e.hand is None and "no hand was tracked at the hole" in e.flags for e in result.events)
    assert result.working_hand is None and result.trial.start is None and result.trial.end is None
    assert result.counts["pegs_placed"].value == 9 and result.outcome.status == UNAVAILABLE
    assert "No hand was tracked" in result.outcome.reasons[0]
    # With no dish to say when an attempt ended, a hand still at work as the recording stops leaves only the last
    # attempt unfinished: the demonstration before it was over.
    trial = whole_test(first=20.0)[:-2]
    result = analyze(monkeypatch, *script(DEMONSTRATION + trial, trial[-1][0] + 1.0, hands=False, stays_at=trial[-1][2]))
    assert [(a["status"], a["progress"]) for a in result.attempts] == [("stopped early", "2 placed, 2 taken out"),
                                                                       ("recording ended", "9 placed, 7 taken out when the recording ended")]


def test_a_hand_of_unknown_side_is_not_given_one(monkeypatch):
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    skeleton.hands[0].side = "unknown"
    result = analyze(monkeypatch, observations, skeleton)
    assert all(e.hand is None for e in result.events) and result.working_hand is None
    assert result.outcome.status == MEASURED  # the hand is still followed to the dish


def test_a_hand_already_at_the_pegs_when_first_seen_makes_the_start_an_estimate(monkeypatch):
    events = whole_test()
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, tracked_from=events[0][0] - 1.05))
    assert result.trial.start is not None and result.outcome.status == ESTIMATED
    assert "already at the pegs" in result.outcome.reasons[0]
    assert result.notes == []  # said with the score, and not a second time
    # Where there is no score to say it with, it is a note.
    cut_short = events[:13]
    result = analyze(monkeypatch, *script(cut_short, cut_short[-1][0] + 2.5, stays_at=2, tracked_from=events[0][0] - 1.05))
    assert result.outcome.value is None and [("already at the pegs" in note) for note in result.notes] == [True]


def test_an_empty_board_that_nobody_touches_is_no_attempt(monkeypatch):
    result = analyze(monkeypatch, *script([], 10.0, hands=False))
    assert result.events == [] and result.attempts == [] and result.trial.status == "not found"
    assert result.outcome.status == UNAVAILABLE and result.counts["pegs_placed"].value == 0


def test_a_peg_put_in_and_out_under_the_hand_is_reported_and_marked(monkeypatch):
    # As in the demo recording: the last peg placed is the first taken out, and
    # the fingers never go further than a peg's length from it in between.
    events = whole_test(out_order=(0, 6, 7, 8, 5, 2, 1, 4, 3))
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0))
    marked = [e for e in result.events if e.site == 0]
    assert [e.kind for e in marked] == ["insert", "remove"]
    assert all(e.confidence == INFERRED and any("stayed" in flag for flag in e.flags) for e in marked)
    assert all(not e.flags for e in result.events if e.site != 0)
    assert result.trial.status == "completed" and result.outcome.status == ESTIMATED
    assert result.outcome.reasons == ["That all nine pegs were placed rests on 1 peg that the cameras saw only with the hand at the hole."]
    assert result.counts["pegs_placed"].value == 9 and "1 of 9 were seen only with the hand at the hole" in result.counts["pegs_placed"].reasons[0]
    assert result.counts["time_placing_s"].status == ESTIMATED  # when the ninth peg went in is known only roughly
    # A common way to do the test, and in the demo recording the peg was plainly placed: the score says what it rests
    # on, and nothing is asked or noted besides.
    assert result.checks == [] and result.notes == []


def lie_over(observations, skeleton, hole, t0, t1, hand=0):
    """Between two instants the palm of a hand lies low over an open hole while
    its fingertips are where they were: the hole's disc is hidden, bare board
    shows around the hand, and the hole reads as filled with a hand at it."""
    during = (skeleton.time >= t0) & (skeleton.time <= t1)
    palm = [j for j in range(21) if j not in nhpt.FINGERTIPS]
    skeleton.hands[hand].xyz[np.ix_(during, palm)] = [*HOLES[hole], TOP + 0.03]
    for seen in observations:
        if t0 <= seen.time <= t1:
            for disc in seen.disc.values():
                disc[hole] = 0.0
            seen.held[hole] = True


def test_a_hand_lying_over_an_open_hole_while_it_places_a_peg_beside_it_is_not_a_second_peg(monkeypatch):
    # Eight pegs go in and come out; hole 4 never holds one. Twice the palm lies
    # over it while the fingertips are at hole 5 next to it: as its peg goes in
    # (9 s) and as it comes out (27 s).
    eight = [(t, kind, hole) for t, kind, hole in whole_test() if hole != 4]
    observations, skeleton = script(eight, eight[-1][0] + 4.0)
    in_5, out_5 = (t for t, _, hole in eight if hole == 5)
    lie_over(observations, skeleton, 4, in_5 - 0.3, in_5 + 0.3)
    lie_over(observations, skeleton, 4, out_5 - 0.3, out_5 + 0.3)
    result = analyze(monkeypatch, observations, skeleton)
    assert [(e.kind, e.site) for e in result.events] == [(kind, hole) for _, kind, hole in eight]
    assert result.trial.status == "stopped early" and result.trial.progress == "8 placed, 8 taken out"
    assert result.outcome.status == UNAVAILABLE and result.counts["pegs_placed"].value == 8
    # What showed at the hole is on its timeline as it was: not read.
    assert [state for _, _, state in result.site_states[4]] == ["empty", "cannot tell", "empty", "cannot tell", "empty"]


def test_fingers_over_an_open_hole_while_the_hand_takes_out_the_peg_beside_it_are_no_peg(monkeypatch):
    # The hand comes to the peg of hole 6 twice before it pulls it out, staying
    # within reach of it in between, and the second time its palm lies over hole 5 beside it, which never holds a peg.
    # Hole 6 is seen as its peg comes out: the fingers at it then are those that took the peg.
    eight = [(t, kind, hole) for t, kind, hole in whole_test(gap=4.0) if hole != 4]
    out_5 = [t for t, kind, hole in eight if hole == 5 and kind == "remove"][0]
    aside = HOLES[5] + np.array([0.0, 0.03])
    first_visit = [(out_5 - 1.7, *HOLES[5], TOP + 0.02), (out_5 - 1.3, *HOLES[5], TOP + 0.02), (out_5 - 0.9, *aside, TOP + 0.02)]
    observations, skeleton = script(eight, eight[-1][0] + 4.0, detour=first_visit)
    for seen in observations:
        if abs(seen.time - out_5) < HANDLING_S:
            for serial in SERIALS:
                seen.sight[serial][5], seen.disc[serial][5] = 1, 0.0 if seen.time < out_5 else 1.0
    # The camera frame read between two readings as the hole changes.
    at = next(n for n, seen in enumerate(observations) if seen.time >= out_5)
    observations.insert(at, replace(observations[at], time=out_5 - 0.05))
    lie_over(observations, skeleton, 4, out_5 - 0.3, out_5 + 0.3)
    result = analyze(monkeypatch, observations, skeleton)
    assert not any(e.site == 4 for e in result.events)
    (taken,) = [e for e in result.events if e.site == 5 and e.kind == "remove"]
    assert taken.evidence["timed_by"] == "the hole was seen changing"
    assert result.counts["pegs_placed"].value == result.counts["pegs_removed"].value == 8


def test_two_seated_pegs_seen_gone_for_a_moment_with_nothing_at_them_stayed_where_they_were(monkeypatch):
    # The camera is knocked once all nine pegs are in: for most of a second the pegs of holes 8 and 9 seem gone, and
    # nothing is within reach of them.
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    full = events[8][0] + 0.6
    for seen in observations:
        if full <= seen.time <= full + 0.7:
            for serial in SERIALS:
                seen.disc[serial][[7, 8]] = 1.0
    assert not any(seen.held[[7, 8]].any() for seen in observations if full - 0.2 <= seen.time <= full + 0.9)
    result = analyze(monkeypatch, observations, skeleton)
    assert [(e.kind, e.site) for e in result.events] == [(kind, hole) for _, kind, hole in events]
    assert len(result.attempts) == 1 and result.trial.status == "completed" and result.outcome.status == MEASURED


def test_a_peg_not_let_go_is_still_a_peg_when_the_hand_is_at_no_other_hole(monkeypatch):
    # The last peg in is the first out and the fingers never leave it, as in the
    # demo recording; meanwhile the palm lies over the next hole, whose own peg
    # is there. Nothing else goes in or comes out on that stay at the board.
    events = whole_test(out_order=(0, 6, 7, 8, 5, 2, 1, 4, 3))
    observations, skeleton = script(events, events[-1][0] + 4.0)
    result = analyze(monkeypatch, observations, skeleton)
    assert result.trial.status == "completed" and result.counts["pegs_placed"].value == 9
    assert [e.kind for e in result.events if e.site == 0] == ["insert", "remove"]
    # That peg was never seen in its hole with the hand away, and the time says what it rests on.
    assert result.outcome.reasons == ["That all nine pegs were placed rests on 1 peg that the cameras saw only with the hand at the hole."]


def test_a_hand_that_steadies_the_board_does_not_undo_the_pegs_beside_it(monkeypatch):
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    # The other hand holds the board by its edge throughout, 3 cm from hole 1 and
    # within a peg's reach of holes 0, 1 and 2: their pegs are never seen without
    # a hand in reach, while the working hand comes and goes.
    edge = HOLES[1] + np.array([-0.03, 0.0])
    skeleton.hands.append(hand_track(skeleton.time, [(0.0, *edge, TOP + 0.01), (skeleton.time[-1], *edge, TOP + 0.01)], side="left"))
    for seen in observations:
        seen.held[[0, 1, 2]] = True
    result = analyze(monkeypatch, observations, skeleton)
    assert result.trial.status == "completed" and result.trial.progress == "9 placed, 9 taken out"
    assert result.outcome.status == ESTIMATED
    assert result.outcome.reasons[-1] == "That all nine pegs were placed rests on 3 pegs that the cameras saw only with the hand at the hole."
    assert result.working_hand_index == 0


def test_a_hand_that_was_at_the_pegs_went_away_and_came_back_was_there_twice(monkeypatch):
    events = whole_test(first=20.0)
    # Told to wait, the patient has the fingers down in the dish from 3 s to 3.6 s
    # and draws the hand back to where it rests. The test begins with a reach at 19 s.
    low, high = TOP + 0.005, 0.10
    waiting = [(2.85, *DISH, high), (3.0, *DISH, low), (3.6, *DISH, low), (3.75, *DISH, high), (4.5, *REST, 0.05), (18.0, *REST, 0.05)]
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, detour=waiting))
    assert result.trial.status == "completed"
    assert result.trial.start == pytest.approx(3.0, abs=0.11) and result.trial.start_span[1] == pytest.approx(19.0, abs=0.2)
    assert result.outcome.status == UNRELIABLE and "went to the pegs 2 times" in result.outcome.reasons[0]
    # A hand that waits with its fingers on the pegs was there once, for as long as it waited.
    resting = [(1.8, *DISH, high), (2.0, *DISH, low), (18.8, *DISH, low)]
    result = analyze(monkeypatch, *script(events, events[-1][0] + 4.0, detour=resting))
    assert result.trial.start == pytest.approx(2.0, abs=0.11) and result.outcome.status == ESTIMATED
    assert "at the pegs for 17.0 s" in result.outcome.reasons[0]


def test_a_last_peg_that_came_to_the_dish_by_a_detour_ends_the_test_unsurely(monkeypatch):
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 20.0)
    # After the last peg is out the hand does not go to the dish: it goes to where
    # it rests, stays there ten seconds, and only then comes down over the dish.
    out = events[-1][0]
    visits = [(0.0, *REST, 0.05)]
    for t, kind, hole in events:
        at_dish = t - 1.0 if kind == "insert" else t + 1.0
        if t != out:
            visits += [(at_dish - 0.15, *DISH, 0.10), (at_dish, *DISH, TOP + 0.005), (at_dish + 0.15, *DISH, 0.10)]
        visits += [(t - HANDLING_S, *HOLES[hole], TOP + 0.05), (t + HANDLING_S, *HOLES[hole], TOP + 0.05)]
    visits += [(out + 1.5, *REST, 0.05), (out + 11.0, *REST, 0.05), (out + 11.85, *DISH, 0.10), (out + 12.0, *DISH, TOP + 0.005),
               (out + 12.15, *DISH, 0.10), (out + 13.0, *REST, 0.05), (skeleton.time[-1] + 1.0, *REST, 0.05)]
    skeleton.hands[0] = hand_track(skeleton.time, visits)
    result = analyze(monkeypatch, observations, skeleton)
    assert result.trial.status == "completed" and result.trial.end == pytest.approx(out + 12.0, abs=0.11)
    assert result.outcome.status == UNRELIABLE
    # The score says why; the check repeats it with what to look at in the video, and no note says it a third time.
    reason = result.outcome.reasons[0]
    assert "went off the board and the dish" in reason and "Please check" not in reason
    assert result.checks == [f"{reason} Please check that the last peg was back then."] and result.notes == []
    assert result.counts["time_placing_s"].status == MEASURED  # the placing half is not touched by it


def test_a_hand_that_one_camera_saw_at_the_dish_makes_the_score_an_estimate(monkeypatch):
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    two_views = analyze(monkeypatch, observations, skeleton)
    assert two_views.outcome.status == MEASURED and two_views.counts["time_placing_s"].status == MEASURED
    # The same hand placed by one camera and its depth sensor whenever it is at the dish.
    hand = skeleton.hands[0]
    at_dish = np.linalg.norm(hand.xyz[:, 0, :2] - DISH, axis=1) < 0.05
    hand.state[at_dish] = ONE_VIEW
    result = analyze(monkeypatch, observations, skeleton)
    assert result.outcome.value == two_views.outcome.value and result.outcome.status == ESTIMATED
    assert result.outcome.reasons == ["Only one camera saw the hand at the dish when the test started and ended, "
                                      "so that could not be checked against a second view."]
    assert result.counts["time_placing_s"].status == ESTIMATED and "when the test started," in result.counts["time_placing_s"].reasons[0]
    # A start that the clinician entered needs no second camera.
    entered = analyze(monkeypatch, observations, skeleton, review={"trial_start_s": 2.0})
    assert "when the test ended," in entered.outcome.reasons[0] and entered.counts["time_placing_s"].status == MEASURED


def hide(observations, hole, t0, t1):
    """Make one hole unreadable between two instants: its disc half covered."""
    for seen in observations:
        if t0 <= seen.time <= t1:
            for disc in seen.disc.values():
                disc[hole] = 0.45


def test_an_unread_stretch_matters_only_at_a_hole_in_which_no_peg_was_seen(monkeypatch):
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    hide(observations, 6, 28.0, 31.0)  # hole 6 had its peg from 3 s to 21 s
    result = analyze(monkeypatch, observations, skeleton)
    assert result.notes == [] and result.counts["pegs_placed"].status == MEASURED and result.outcome.status == MEASURED
    # Eight pegs placed and taken out. Hole 0, in which none was seen, could not be read for three seconds.
    eight = [(t, kind, hole) for t, kind, hole in events if hole != 0]
    observations, skeleton = script(eight, eight[-1][0] + 4.0)
    hide(observations, 0, 10.0, 13.0)
    result = analyze(monkeypatch, observations, skeleton)
    assert result.trial.progress == "8 placed, 8 taken out" and result.counts["pegs_placed"].value == 8
    (note,) = [note for note in result.notes if "could not be read" in note]
    assert note.startswith("No peg was seen in hole 1, but") and "3.2 s" in note
    # The test has no time, so the note says why, and the counts it affects repeat it in the same words.
    assert result.counts["pegs_placed"].status == ESTIMATED and note in result.counts["pegs_placed"].reasons and note not in result.outcome.reasons


def test_a_board_that_was_followed_is_mentioned_only_if_it_went_far(monkeypatch):
    events = whole_test()
    for shift, mentioned in ((0.2 * PITCH, False), (0.6 * PITCH, True)):
        observations, skeleton = script(events, events[-1][0] + 4.0)
        for seen in observations[100:]:
            seen.pose = Pose(0.0, (shift, 0.0))
        result = analyze(monkeypatch, observations, skeleton)
        assert any("The board was moved" in check and "Please check" in check for check in result.checks) == mentioned
        assert not any("The board was moved" in note for note in result.notes)
        assert result.apparatus["moved_m"] == pytest.approx(shift, abs=1e-4)


def test_a_pose_read_at_one_instant_is_not_where_the_board_went(monkeypatch):
    # As when a stuck peg is pulled out with the board: lifted on one side, the board lays its discs a spacing over for
    # one reading at 10 s, and for the last reading of the recording. It lies a third of a spacing off from 20 s on.
    events = whole_test()
    observations, skeleton = script(events, events[-1][0] + 4.0)
    for seen in observations:
        if seen.time >= 20.0:
            seen.pose = Pose(0.0, (PITCH / 3, 0.0))
    (lifted,) = [seen for seen in observations if seen.time == 10.0]
    for seen in (lifted, observations[-1]):
        seen.pose = Pose(0.0, (PITCH, 0.0))
    result = analyze(monkeypatch, observations, skeleton)
    assert not any("The board was moved" in check for check in result.checks)
    assert result.apparatus["moved_m"] == pytest.approx(PITCH / 3, abs=1e-4)


def test_two_camera_views_too_few_trips_and_the_start_is_not_timed(monkeypatch):
    # Two pegs placed and the patient stops: one trip between holes and dish is not
    # enough to say where the pegs are kept.
    result = analyze(monkeypatch, *script([(3.0, "insert", 4), (5.0, "insert", 5)], 12.0))
    assert result.trial.start is None and result.trial.status == "stopped early" and result.trial.progress == "2 placed, 0 taken out"
    assert "dish" not in result.apparatus and "too few times" in result.counts["time_placing_s"].reasons[0] or \
        "Only 2 of the nine holes" in result.counts["time_placing_s"].reasons[0]


# ---------------------------------------------------------------------------------
# Pieces of the trial on their own
# ---------------------------------------------------------------------------------


def event(kind, time, site=0):
    return Event(kind, time, time - 0.2, time + 0.2, site=site, evidence={"hand_index": 0, "timed_by": "the hole was seen changing"})


def test_a_peg_pulled_out_and_put_straight_back_does_not_end_the_attempt():
    fumble = [event("insert", 2.0), event("remove", 3.0), event("insert", 4.0), event("insert", 6.0, 1)]
    assert len(nhpt.split_attempts(fumble, 0, lambda t0, t1: False)) == 1
    assert [len(a) for a in nhpt.split_attempts(fumble, 0, lambda t0, t1: True)] == [2, 2]


def stayed(kind, time, site=0):
    """An event at a hole that was hidden only while the hand was at it."""
    marked = event(kind, time, site)
    marked.confidence, marked.flags = INFERRED, ["the hand stayed at the hole: a peg not let go, or fingers lying over the hole"]
    return marked


def test_a_hole_hidden_under_a_passing_hand_does_not_begin_an_attempt():
    done = [event("insert", 2.0), event("remove", 3.0)]
    assert [len(a) for a in nhpt.split_attempts(done + [stayed("insert", 8.0, 4), stayed("remove", 8.4, 4)], 0, lambda t0, t1: True)] == [4]
    assert [len(a) for a in nhpt.split_attempts(done + [event("insert", 8.0, 4), event("remove", 9.0, 4)], 0, lambda t0, t1: True)] == [2, 2]


def test_a_hole_counts_one_peg_put_in_and_one_taken_out():
    # Hole 1: a peg pushed into its mouth and lifted out again before it is seated (the hand stayed), then seated; once the
    # board holds all it is to hold, taken out, put back and taken out again. Hole 2: taken out, and put back for good.
    # Hole 4 held a peg when the attempt began; it is taken out and put back. Hole 8 is seen filled only with the hand at it.
    events = [stayed("insert", 1.0, 0), stayed("remove", 1.3, 0), event("insert", 2.0, 0), event("insert", 3.0, 1), event("insert", 4.0, 2),
              event("remove", 5.0, 3), event("insert", 5.5, 3), event("remove", 6.0, 0), event("insert", 6.5, 0), event("remove", 7.0, 0),
              event("remove", 8.0, 1), event("insert", 8.5, 1), stayed("insert", 9.0, 7), stayed("remove", 9.4, 7)]
    inserts, removes, why = nhpt.one_per_hole(events, began_with=[3])
    # The insertion whose peg stayed, and the last removal of a hole left empty.
    assert [(e.site, e.time) for e in inserts] == [(0, 2.0), (1, 3.0), (2, 4.0), (7, 9.0)]
    assert [(e.site, e.time) for e in removes] == [(0, 7.0), (7, 9.4)]
    assert {(e.kind, e.site, e.time): why[id(e)] for e in events if id(e) in why} == {
        ("insert", 0, 1.0): nhpt.SAME_HOLE, ("remove", 0, 1.3): nhpt.SAME_HOLE, ("remove", 0, 6.0): nhpt.SAME_HOLE,
        ("insert", 0, 6.5): nhpt.SAME_HOLE, ("insert", 3, 5.5): nhpt.SAME_HOLE, ("insert", 1, 8.5): nhpt.SAME_HOLE,
        ("remove", 3, 5.0): nhpt.PUT_BACK, ("remove", 1, 8.0): nhpt.PUT_BACK}
    assert all(id(e) not in why for e in inserts + removes)
    # The peg of hole 4 is counted as standing there when the attempt began, and the one of hole 8 with what it rests on.
    count = nhpt._count(inserts, 1, True, [])
    assert count.value == 5 and count.status == ESTIMATED
    assert count.reasons == ["1 of 4 were seen only with the hand at the hole, where fingers lying over a hole can look like a peg."]
    assert nhpt._count(inserts[:3], 1, True, []).status == MEASURED


def test_a_peg_seated_last_counts_though_the_board_was_full_for_a_moment_before():
    # The ninth peg is pushed into its hole and lifted out again before it is seated: the hand that stayed at the
    # hole held no seated peg, and the peg that stayed is the one seated afterward.
    placing = [event("insert", 1.0 + n, n) for n in range(8)]
    events = placing + [stayed("insert", 9.0, 8), stayed("remove", 9.5, 8), event("insert", 10.0, 8)] + [event("remove", 12.0 + n, n) for n in range(9)]
    inserts, removes, why = nhpt.one_per_hole(events, began_with=[])
    assert inserts[-1].time == 10.0 and len(removes) == 9 and [why[id(e)] for e in events[8:10]] == [nhpt.SAME_HOLE] * 2
    # Left in the board when the attempt ends, the peg was put back into its hole, and no removal of it counts.
    inserts, removes, why = nhpt.one_per_hole(events[:11], began_with=[])
    assert inserts[-1].time == 10.0 and removes == [] and why[id(events[9])] == nhpt.PUT_BACK


def test_the_board_is_full_with_the_pegs_seen_seated_and_those_that_stood_in_it():
    placing = [event("insert", 1.0 + n, n) for n in range(8)]
    # A peg seen in hole 9 only under the hand does not fill the board: hole 1's peg, taken out and seated again before
    # hole 9's peg is seated, was in the board when it was first full, and counts.
    events = placing + [stayed("insert", 9.0, 8), stayed("remove", 9.5, 8), event("remove", 9.7, 0), event("insert", 9.9, 0),
                        event("insert", 10.0, 8)]
    inserts, _, _ = nhpt.one_per_hole(events, began_with=[])
    assert [(e.site, e.time) for e in inserts][-2:] == [(0, 9.9), (8, 10.0)]
    # Nor does it count where a peg was seen seated in the hole later, after the board held the most pegs it was to hold.
    events = sorted(placing + [stayed("insert", 4.2, 8), stayed("remove", 4.6, 8), event("remove", 9.0, 0), event("insert", 10.0, 8)],
                    key=lambda e: e.time)
    inserts, _, _ = nhpt.one_per_hole(events, began_with=[])
    assert (inserts[-1].site, inserts[-1].time) == (8, 10.0)
    # A peg that was in hole 9 when the attempt began is in the board as much as one put there: the board held the most
    # pegs (two) as hole 1 was first filled, so its first peg counts.
    events = [event("insert", 1.0, 0), event("remove", 1.5, 0), event("insert", 1.7, 0), event("remove", 2.0, 8), event("insert", 3.0, 1)]
    inserts, _, _ = nhpt.one_per_hole(events, began_with=[8])
    assert [(e.site, e.time) for e in inserts] == [(0, 1.0), (1, 3.0)]


def test_fingers_over_an_emptied_hole_take_no_peg_out_of_it():
    # Hole 1 seen filled again only under the hand after its peg came out: fingers lying over it, or the peg pushed back
    # into its mouth and lifted out without being let go. Either way the peg left its seat when it was first taken out.
    events = [event("insert", 1.0, 0), event("remove", 5.0, 0), stayed("insert", 8.0, 0), stayed("remove", 9.0, 0)]
    _, removes, why = nhpt.one_per_hole(events, began_with=[])
    assert [e.time for e in removes] == [5.0] and [why[id(e)] for e in events[2:]] == [nhpt.SAME_HOLE] * 2


def test_holes_are_named_as_people_count_them():
    assert nhpt._holes_named([0]) == "hole 1"
    assert nhpt._holes_named([8, 0]) == "holes 1 and 9" and nhpt._holes_named([4, 0, 2]) == "holes 1, 3 and 5"


def test_a_peg_of_another_attempt_says_where_it_lies_against_the_timed_part_if_that_is_known():
    timed = Trial(10.0, 30.0)
    assert [nhpt._why_not_counted(t, timed) for t in (5.0, 20.0, 35.0)] == [nhpt.BEFORE_START, nhpt.OTHER_ATTEMPT, nhpt.AFTER_END]
    # Before a start that was not found, or after an end that was not, nothing is claimed but whose the peg is.
    assert nhpt._why_not_counted(5.0, Trial(None, 30.0)) == nhpt.OTHER_ATTEMPT
    assert nhpt._why_not_counted(35.0, Trial(10.0, None)) == nhpt.OTHER_ATTEMPT


def test_pegs_in_the_board_at_the_start_belong_to_the_first_attempt():
    events = [event("remove", 2.0), event("remove", 3.0, 1), event("insert", 8.0), event("remove", 9.0)]
    assert [len(a) for a in nhpt.split_attempts(events, 2, lambda t0, t1: True)] == [2, 2]
    assert [len(a) for a in nhpt.split_attempts(events, 3, lambda t0, t1: True)] == [4]


def test_the_dish_is_where_the_hand_keeps_going_between_pegs():
    times = np.arange(0.0, 20.0, 0.02)
    event_times = np.arange(2.0, 20.0, 2.0)
    # At each event the hand is at the board; halfway between, at the dish. One trip
    # goes off to the other side instead (a dropped peg).
    swing = 0.5 - 0.5 * np.cos(np.pi * times)  # 0 at the events, 1 halfway between
    target = np.where((times > 8.0) & (times < 10.0), -1.0, 1.0)[:, None] * np.array([0.02, 0.17])
    reach = swing[:, None] * target
    inserts = [event("insert", t, n) for n, t in enumerate(event_times)]
    dish = nhpt.find_dish([reach], times, inserts, HOLES, PITCH, 2 * RADIUS)
    assert np.allclose(dish["center"], [0.02, 0.17], atol=0.005)
    # Every trip to the dish turned at the same spot: the dish is a peg's thickness wide around it.
    assert dish["radius"] == pytest.approx(2 * RADIUS, abs=0.002)
    assert dish["leave"] == pytest.approx(0.5 * np.linalg.norm(HOLES - dish["center"], axis=1).min())
    assert nhpt.find_dish([reach], times, inserts[:3], HOLES, PITCH, 2 * RADIUS) is None  # two trips are too few to be sure
    assert nhpt.find_dish([0.2 * reach], times, inserts, HOLES, PITCH, 2 * RADIUS) is None  # a hand that never leaves the board


def test_the_dish_is_found_from_the_hand_that_carried_each_peg():
    times = np.arange(0.0, 20.0, 0.02)
    event_times = np.arange(2.0, 20.0, 2.0)
    swing = 0.5 - 0.5 * np.cos(np.pi * times)
    working = swing[:, None] * np.array([0.02, 0.17])
    resting = np.tile([-0.25, -0.05], (len(times), 1))  # the other hand lies still, farther from the board than the dish
    # The working hand is tracked as hand 1 while it puts four pegs in and as hand 0
    # afterward, when it takes them out; before that, hand 0 was the resting hand.
    switch = event_times[4] - 1.0
    first = np.where((times < switch)[:, None], resting, working)
    second = np.where((times < switch)[:, None], working, np.nan)
    events = [event("insert", t, n) for n, t in enumerate(event_times[:4])] + [event("remove", t, n) for n, t in enumerate(event_times[4:8])]
    for e in events[:4]:
        e.evidence["hand_index"] = 1
    dish = nhpt.find_dish([first, second], times, events, HOLES, PITCH, 2 * RADIUS)
    assert np.allclose(dish["center"], [0.02, 0.17], atol=0.005)


def test_the_dish_is_as_wide_as_the_hand_was_seen_to_go_for_pegs():
    times = np.arange(0.0, 20.0, 0.02)
    event_times = np.arange(2.0, 20.0, 2.0)
    swing = 0.5 - 0.5 * np.cos(np.pi * times)
    # The pegs lie spread out: trip n turns up to 3 cm to either side of the dish's middle.
    spread = np.interp(times, event_times[:-1] + 1.0, np.linspace(-0.03, 0.03, len(event_times) - 1))
    reach = swing[:, None] * (np.array([0.0, 0.17]) + spread[:, None] * np.array([1.0, 0.0]))
    dish = nhpt.find_dish([reach], times, [event("insert", t, n) for n, t in enumerate(event_times)], HOLES, PITCH, 2 * RADIUS)
    assert np.allclose(dish["center"], [0.0, 0.17], atol=0.005) and dish["radius"] == pytest.approx(0.03 + 2 * RADIUS, abs=0.003)


def test_where_the_hand_was_before_and_after_the_test_does_not_move_the_dish():
    times = np.arange(0.0, 20.0, 0.02)
    event_times = np.arange(6.0, 15.0, 2.0)  # five events, four trips to the dish between them
    swing = 0.5 - 0.5 * np.cos(np.pi * times)
    reach = swing[:, None] * np.array([0.02, 0.17])
    reach[(times < 5.0) | (times > 15.0)] = [0.4, -0.3]  # in the patient's lap before and after
    inserts = [event("insert", t, n) for n, t in enumerate(event_times)]
    assert np.allclose(nhpt.find_dish([reach], times, inserts, HOLES, PITCH, 2 * RADIUS)["center"], [0.02, 0.17], atol=0.005)


def test_a_dip_into_the_dish_lasts_from_the_fingers_getting_down_to_their_coming_up():
    times = np.arange(0.0, 6.0, 0.02)
    # Down in 0.3 s, a slow sinking by less than a peg's thickness while the
    # fingers close, then up and away; later a second dip.
    height = np.interp(times, [0.0, 2.0, 2.3, 3.0, 3.3, 4.0, 4.2, 4.6, 4.8, 6.0], [0.15, 0.15, 0.03, 0.026, 0.15, 0.15, 0.03, 0.03, 0.15, 0.15])
    (first, last), (again, up) = nhpt.dips(height, height.min(), 0.011)
    assert times[first] == pytest.approx(2.28, abs=0.03) and times[last] == pytest.approx(3.03, abs=0.03)
    assert times[again] == pytest.approx(4.18, abs=0.03) and times[up] == pytest.approx(4.62, abs=0.03)
    assert nhpt.dips(np.full(50, 0.15), 0.15, 0.011) == [(0, 49)]  # a hand that never comes down was there throughout
    ((down, to_the_end),) = nhpt.dips(height[:140], height.min(), 0.011)  # one that does not come up again
    assert abs(down - first) <= 1 and to_the_end == 139
    # Against the lowest point of a visit on which the hand got further down elsewhere, this stay was a hover.
    assert nhpt.dips(height, 0.0, 0.011) == []


def test_a_hand_hovering_over_the_dish_is_not_yet_at_the_pegs():
    times = np.arange(0.0, 4.0, 0.02)
    # It waits 7 to 9 cm above the table, bobbing up and down, and then comes down for a peg.
    height = np.interp(times, [0.0, 0.5, 1.0, 1.5, 2.0, 2.4, 3.0, 3.3, 4.0], [0.09, 0.07, 0.09, 0.07, 0.09, 0.02, 0.012, 0.09, 0.09])
    ((first, last),) = nhpt.dips(height, height.min(), 0.022)
    assert times[first] == pytest.approx(2.34, abs=0.03) and times[last] == pytest.approx(3.08, abs=0.03)


def test_the_lowest_point_is_one_the_fingertips_stayed_at():
    heights = np.array([0.060, 0.041, 0.022, 0.020, 0.003, 0.019, 0.021, 0.040])  # one sample 17 mm below its neighbors
    assert nhpt.lowest_kept(heights, 1) == pytest.approx(0.003)
    assert nhpt.lowest_kept(heights, 2) == pytest.approx(0.019)  # the lowest height seen twice in a row
    assert nhpt.lowest_kept(heights[:1], 2) == pytest.approx(0.060)  # a stay of one sample
    # Sixty samples a second: a height counts when it was held for four in a row.
    times = np.arange(0.0, 2.0, 1.0 / 60.0)
    low = np.interp(times, [0.0, 0.5, 0.7, 1.3, 1.5, 2.0], [0.10, 0.10, 0.02, 0.02, 0.10, 0.10])
    low[np.argmin(np.abs(times - 1.0))] = 0.0  # a single wrong sample, 2 cm lower
    tips = np.repeat(np.column_stack([np.tile(DISH, (len(times), 1)), low])[:, None, :], 5, axis=1)
    (stay,) = nhpt.reaches_into_dish(times, tips, {"center": DISH, "radius": 0.05, "leave": 0.08}, HOLES, 0.005)
    # At the pegs within 1 cm of 2 cm, not of the wrong sample: from the end of the way down.
    assert stay.touches[0][0] == pytest.approx(0.675, abs=0.02) and stay.touches[-1][1] == pytest.approx(1.325, abs=0.02)


def test_a_hand_bringing_a_peg_has_arrived_when_it_stops_coming_down():
    times = np.arange(0.0, 3.0, 1.0 / 60.0)
    # As at the end of the demo recording: down fast to 5 cm over the pegs, where
    # the peg is dropped; a pause; then the hand sinks slowly onto the pile.
    height = np.interp(times, [0.0, 0.2, 0.5, 1.0, 1.6, 3.0], [0.11, 0.11, 0.045, 0.042, 0.021, 0.021])
    assert times[nhpt.end_of_descent(times, height, slack=0.011)] == pytest.approx(0.47, abs=0.04)
    # It waits high over the dish first and comes down afterward.
    waiting = np.interp(times, [0.0, 1.5, 1.8, 3.0], [0.12, 0.12, 0.03, 0.03])
    assert times[nhpt.end_of_descent(times, waiting, slack=0.011)] == pytest.approx(1.78, abs=0.04)
    assert nhpt.end_of_descent(times, np.full(len(times), 0.05), slack=0.011) == 0  # it never comes down at all


def test_a_hand_that_put_a_peg_down_has_let_go_when_its_fingertips_come_up():
    for rate in (30.0, 60.0):
        times = np.arange(0.0, 2.0, 1.0 / rate)
        samples = int(nhpt.STAYED_S * rate) + 1
        # From when it came down it stays on the pile, 3 cm up, with a fingertip pressed 2 cm lower between two pegs for
        # a tenth of a second; it lifts at 1.2 s and is 4.1 cm up, a peg's thickness higher, at 1.23 s.
        height = np.interp(times, [0.0, 1.2, 1.4, 2.0], [0.03, 0.03, 0.10, 0.10])
        height[(times > 0.45) & (times < 0.55)] = 0.01
        lifted, stayed_at, came_back = nhpt.lift_off(times, height, 0.011, samples, left_dish=True)
        assert lifted == pytest.approx(1.23, abs=1.0 / rate) and stayed_at == pytest.approx(0.03) and not came_back
        # Still down there when the stay ends: it let go by then if it left the dish, and it is not seen if it was lost.
        assert nhpt.lift_off(times[:30], height[:30], 0.011, samples, left_dish=True)[0] == pytest.approx(times[29])
        assert nhpt.lift_off(times[:30], height[:30], 0.011, samples, left_dish=False)[0] is None
        # Stopped 6 cm up, it rose to 12 cm and came down onto the pile at 1 s: it went away and came back.
        away = np.interp(times, [0.0, 0.5, 1.0, 1.5, 1.7, 2.0], [0.06, 0.12, 0.02, 0.02, 0.10, 0.10])
        lifted, stayed_at, came_back = nhpt.lift_off(times, away, 0.011, samples, left_dish=True)
        assert stayed_at == pytest.approx(0.02) and came_back and lifted == pytest.approx(1.53, abs=1.0 / rate)
        # Stopped 2 cm higher than it then sank to, it did not; nor did one that stopped 4.5 cm up, four pegs' thickness
        # higher, and then lowered the peg onto the pile.
        sank = np.interp(times, [0.0, 0.5, 1.5, 1.7, 2.0], [0.04, 0.02, 0.02, 0.10, 0.10])
        assert not nhpt.lift_off(times, sank, 0.011, samples, left_dish=True)[2]
        lowered = np.interp(times, [0.0, 0.4, 0.8, 1.5, 1.7, 2.0], [0.075, 0.075, 0.03, 0.03, 0.10, 0.10])
        assert nhpt.lift_off(times, lowered, 0.011, samples, left_dish=True) == (pytest.approx(1.53, abs=1.0 / rate), pytest.approx(0.03), False)
        # Rising by more than three pegs' thickness, to that much above where it stayed, is going away.
        for rise, went_away in ((2.7, False), (3.3, True)):
            up_and_back = np.interp(times, [0.0, 0.3, 0.5, 0.7, 1.5, 1.7, 2.0], [0.024, 0.024, 0.024 + rise * 0.011, 0.02, 0.02, 0.10, 0.10])
            assert nhpt.lift_off(times, up_and_back, 0.011, samples, left_dish=True)[2] == went_away
        # Rising 3.6 cm from a fingertip pressed between pegs for a moment, but only 1.6 cm above where it then stayed, is not.
        pressed = np.interp(times, [0.0, 0.3, 0.5, 0.7, 1.5, 1.7, 2.0], [0.035, 0.035, 0.046, 0.03, 0.03, 0.10, 0.10])
        pressed[(times > 0.2) & (times < 0.26)] = 0.01
        assert nhpt.lift_off(times, pressed, 0.011, samples, left_dish=True)[1:] == (pytest.approx(0.03), False)
        # Fingertips held 1.5 cm lower than they then rest on top of the pile, for 0.3 s, are where the hand stayed; for
        # a little over a tenth of a second, they are not.
        for held, lifted in ((0.3, 0.43), (0.12, 1.07)):
            nested = np.interp(times, [0.0, 0.1, 0.12, 0.12 + held, 0.14 + held, 1.04, 1.24, 2.0],
                               [0.05, 0.05, 0.02, 0.02, 0.035, 0.035, 0.10, 0.10])
            assert nhpt.lift_off(times, nested, 0.011, samples, left_dish=True)[0] == pytest.approx(lifted, abs=1.0 / rate)


def test_the_moment_the_last_peg_was_let_go_is_not_always_seen():
    fetched = [reach(1.0, [(1.2, 1.5)], floor=0.010), reach(5.0, [(5.2, 5.5)], floor=0.012), reach(9.0, [(9.2, 9.5)], floor=0.011)]
    down = reach(29.5, [(29.8, 31.0)], left=31.5, came_down=29.8, went_on=False, stayed_at=0.02, lifted=31.0)
    assert nhpt.let_go(down, fetched, 0.011, False) == (31.0, None)
    # Fingertips that stayed more than four pegs' thickness above where they got down to the pegs earlier (11 mm) were
    # above the pile.
    assert nhpt.let_go(replace(down, stayed_at=0.011 + 4 * 0.011 - 0.001), fetched, 0.011, False) == (31.0, None)
    held, why = nhpt.let_go(replace(down, stayed_at=0.011 + 4 * 0.011 + 0.001), fetched, 0.011, False)
    assert held is None and "stayed above the other pegs" in why
    # One stay in which a fingertip read lower than in the others does not move where the pegs are taken to lie.
    low_once = fetched + [reach(13.0, [(13.2, 13.5)], floor=0.0)]
    assert nhpt.let_go(replace(down, stayed_at=0.0105 + 4 * 0.011 - 0.001), low_once, 0.011, False) == (31.0, None)
    assert nhpt.let_go(down, [], 0.011, False)[0] is None  # how high the pegs lie is not known
    assert "came back" in nhpt.let_go(replace(down, came_back=True), fetched, 0.011, False)[1]
    assert "lost from sight" in nhpt.let_go(replace(down, lifted=None), fetched, 0.011, False)[1]
    assert "next attempt" in nhpt.let_go(down, fetched, 0.011, True)[1]


def stays(times, over, low):
    """Fingertips that are over the dish where ``over`` and at height ``low``."""
    xy = np.where(over[:, None], DISH, [0.0, 0.0])
    return np.repeat(np.column_stack([xy, low])[:, None, :], 5, axis=1)


def test_every_stay_of_the_hand_over_the_dish_is_found():
    times = np.arange(0.0, 12.0, 0.02)
    over = ((times > 2.0) & (times < 3.0)) | ((times > 6.0) & (times < 7.0))
    low = np.interp(times, [2.0, 2.3, 2.8, 3.0, 6.0, 6.4, 7.0], [0.15, 0.03, 0.03, 0.15, 0.15, 0.03, 0.03])
    tips = stays(times, over, low)
    tips[times < 1.0] = np.nan  # not tracked at first
    dish = {"center": DISH, "radius": 0.05, "leave": 0.08}
    first, second = nhpt.reaches_into_dish(times, tips, dish, HOLES, 0.011)
    assert first.entered == pytest.approx(2.02, abs=0.03) and first.left == pytest.approx(2.98, abs=0.03) and first.tracked_before
    # At the pegs from two pegs' thickness above the lowest point; done coming down a little later.
    assert first.touches == [pytest.approx((2.25, 2.84), abs=0.03)] and first.came_down == pytest.approx(2.28, abs=0.03)
    assert second.entered == pytest.approx(6.02, abs=0.03) and second.touches[0][0] == pytest.approx(6.33, abs=0.03)
    # A hand first tracked when it is already over the dish.
    (late,) = nhpt.reaches_into_dish(times[times > 2.5], tips[times > 2.5], dish, HOLES, 0.011)[:1]
    assert not late.tracked_before and late.entered == pytest.approx(2.52, abs=0.03)


def test_a_hand_busy_at_the_pegs_may_wander_off_the_middle_of_the_dish():
    times = np.arange(0.0, 6.0, 0.02)
    # It comes to the dish, drifts 6 cm from its middle while it fumbles for a peg,
    # comes back and leaves for the board, 25 cm away.
    off = np.interp(times, [0.0, 1.0, 1.5, 2.5, 3.0, 4.0, 4.5, 6.0], [0.25, 0.25, 0.0, 0.06, 0.06, 0.0, 0.25, 0.25])
    low = np.interp(times, [0.0, 1.0, 1.5, 4.0, 4.5, 6.0], [0.15, 0.15, 0.03, 0.03, 0.15, 0.15])
    tips = np.repeat(np.column_stack([DISH[0] + off, np.full(len(times), DISH[1]), low])[:, None, :], 5, axis=1)
    (stay,) = nhpt.reaches_into_dish(times, tips, {"center": DISH, "radius": 0.04, "leave": 0.08}, HOLES, 0.011)
    assert stay.entered == pytest.approx(1.42, abs=0.03) and stay.left == pytest.approx(4.16, abs=0.03)
    # With nowhere to wander to, the same hand makes two stays.
    assert len(nhpt.reaches_into_dish(times, tips, {"center": DISH, "radius": 0.04, "leave": 0.04}, HOLES, 0.011)) == 2


def reach(entered, touches, left=None, came_down=None, tracked_before=True, went_on=True, detour=False, **fingertips):
    """A stay over the dish; ``fingertips`` gives what they did in it (``floor``, ``stayed_at``, ``came_back``, ``lifted``)."""
    return Reach(entered, touches[-1][1] + 0.1 if left is None else left, touches[0][0] if came_down is None else came_down, touches,
                 tracked_before, went_on, detour, **fingertips)


def test_each_visit_to_the_pegs_is_a_trip_for_a_peg():
    early, fetch = reach(1.0, [(1.2, 1.4)]), reach(4.0, [(4.3, 4.5), (5.0, 5.2)])
    assert nhpt.trips_for_pegs([[early, fetch]], 0.0, 6.0) == [(early, [(1.2, 1.4)]), (fetch, [(4.3, 4.5), (5.0, 5.2)])]
    assert nhpt.trips_for_pegs([[early, fetch]], 0.0, 3.0) == [(early, [(1.2, 1.4)])]
    # A stay that also held the end of the attempt before: only what came after it counts.
    assert nhpt.trips_for_pegs([[early, fetch]], 4.3, 6.0) == [(fetch, [(5.0, 5.2)])]
    assert nhpt.trips_for_pegs([[early, fetch]], 5.5, 6.0) == []
    # Stays with no trip to the board between them are one visit: the hand felt
    # for a peg, lifted off, and came down again before it carried one away.
    felt, hover = reach(1.0, [(1.2, 1.4)], went_on=False), reach(2.0, [], left=2.5, came_down=2.0, went_on=False)
    assert nhpt.trips_for_pegs([[felt, hover, fetch]], 0.0, 6.0) == [(felt, [(1.2, 1.4), (4.3, 4.5), (5.0, 5.2)])]
    # Another hand's stays are that hand's visits, whenever they were.
    resting = reach(0.5, [(0.5, 9.0)], went_on=False)
    assert nhpt.trips_for_pegs([[resting], [felt, hover, fetch]], 0.0, 6.0) == [(resting, [(0.5, 9.0)]), (felt, [(1.2, 1.4), (4.3, 4.5), (5.0, 5.2)])]
    # A hand that was at the pegs, went off the apparatus and came back was there twice.
    fiddled, back = reach(1.0, [(1.2, 1.4)], went_on=False), reach(4.0, [(4.3, 4.5), (5.0, 5.2)], detour=True)
    assert nhpt.trips_for_pegs([[fiddled, back]], 0.0, 6.0) == [(fiddled, [(1.2, 1.4)]), (back, [(4.3, 4.5), (5.0, 5.2)])]


def hand_over(times, points):
    """Fingertips, (T, 5, 3), moving in straight lines between (time, x, y, z) points."""
    points = np.array(points)
    return np.repeat(np.stack([np.interp(times, points[:, 0], points[:, k]) for k in (1, 2, 3)], axis=1)[:, None, :], 5, axis=1)


def test_stays_over_the_dish_without_a_trip_to_the_board_between_them_are_one_visit():
    times = np.arange(0.0, 12.0, 0.02)
    dish = {"center": DISH, "radius": 0.04, "leave": 0.08}
    aside = (DISH[0] + 0.12, DISH[1] + 0.05)  # beside the dish, away from the board
    # The hand hovers 6 cm over the dish, moves aside, comes back and down to the
    # pegs, carries one to hole 4, and comes back for the next.
    tips = hand_over(times, [(0.0, *aside, 0.06), (1.0, *DISH, 0.06), (2.0, *DISH, 0.06), (2.5, *aside, 0.06), (3.5, *aside, 0.06),
                             (4.0, *DISH, 0.06), (4.3, *DISH, 0.01), (4.8, *DISH, 0.01), (5.0, *DISH, 0.06), (6.0, *HOLES[4], 0.06),
                             (7.0, *DISH, 0.06), (7.3, *DISH, 0.01), (7.8, *DISH, 0.06), (9.0, *aside, 0.06), (12.0, *aside, 0.06)])
    hover, fetch, again = nhpt.reaches_into_dish(times, tips, dish, HOLES, 0.011)
    assert (hover.went_on, fetch.went_on, again.went_on) == (False, True, False)
    # The hover was not at the pegs: on the same visit the fingertips got 5 cm lower.
    assert hover.touches == [] and fetch.touches == [pytest.approx((4.18, 4.89), abs=0.03)]
    assert [first.entered for first, _ in nhpt.trips_for_pegs([[hover, fetch, again]], 0.0, 12.0)] == [fetch.entered, again.entered]
    # Moving aside by 13 cm is not going off the apparatus, whose farthest hole is 21 cm from the dish.
    assert not (hover.detour or fetch.detour or again.detour)
    # Going to rest 33 cm from the dish and coming back is; so is the same after a trip to the board.
    tips = hand_over(times, [(0.0, *DISH, 0.06), (0.5, *DISH, 0.01), (1.0, *DISH, 0.06), (2.0, *REST, 0.06), (3.0, *REST, 0.06),
                             (4.0, *DISH, 0.06), (4.3, *DISH, 0.01), (5.0, *DISH, 0.06), (6.0, *HOLES[4], 0.06), (7.0, *REST, 0.06),
                             (8.0, *DISH, 0.06), (8.3, *DISH, 0.01), (9.0, *DISH, 0.06), (10.0, *HOLES[4], 0.06), (11.0, *DISH, 0.01),
                             (12.0, *DISH, 0.06)])
    first, second, third, fourth = nhpt.reaches_into_dish(times, tips, dish, HOLES, 0.011)
    assert (first.detour, second.detour, third.detour, fourth.detour) == (False, True, True, False)
    assert [stay.entered for stay, _ in nhpt.trips_for_pegs([[first, second, third, fourth]], 0.0, 12.0)] == [
        first.entered, second.entered, third.entered, fourth.entered]
    # Each stay still has its own moment of coming down, for a peg that is brought back.
    assert hover.came_down == pytest.approx(hover.entered) and fetch.came_down == pytest.approx(4.25, abs=0.05)


def test_fingers_at_a_peg_are_timed_by_when_they_came_and_went():
    times = np.arange(0.0, 6.0, 0.02)
    foot = np.array([HOLES[4][0], HOLES[4][1], TOP])
    grip = (HOLES[4][0], HOLES[4][1], TOP + 0.02)  # on the peg, below its top
    hand = hand_track(times, [(0.0, 0.0, 0.2, 0.1), (2.0, *grip), (2.6, *grip), (3.0, 0.0, 0.2, 0.1), (6.0, 0.0, 0.2, 0.1)])
    seen = nhpt.hand_at_peg(Skeleton3D(times, [hand], []), foot, 0.0, 6.0, slack=0.011)
    assert seen["hand"] == 0 and seen["gap"] < 0.001
    assert seen["visits"] == [pytest.approx((2.0, 2.6), abs=0.1)]
    twice = hand_track(times, [(0.0, 0.0, 0.2, 0.1), (1.0, *grip), (1.2, *grip), (2.0, 0.0, 0.2, 0.1), (4.0, *grip), (4.2, *grip), (6.0, 0.0, 0.2, 0.1)])
    visits = nhpt.hand_at_peg(Skeleton3D(times, [twice], []), foot, 0.0, 6.0, slack=0.011)["visits"]
    assert visits == [pytest.approx((1.0, 1.2), abs=0.12), pytest.approx((4.0, 4.2), abs=0.12)]
    away = hand_track(times, [(0.0, 0.0, 0.2, 0.1), (6.0, 0.0, 0.2, 0.1)])
    assert nhpt.hand_at_peg(Skeleton3D(times, [away], []), foot, 0.0, 6.0, slack=0.011) is None
    assert nhpt.hand_at_peg(Skeleton3D(times, [], []), foot, 0.0, 6.0, slack=0.011) is None


def test_an_event_hidden_from_view_with_the_hand_there_twice_is_only_inferred(monkeypatch):
    # Hole 4 is out of sight from 2 s to 12 s (a peg is in front of it for
    # every camera); it was empty before and holds a peg after.
    times = np.round(np.arange(0.0, 15.0, STEP), 3)
    observations = []
    for t in times:
        hidden = 2.0 <= t < 12.0
        disc = {s: with_hole(4, 0.0 if t >= 2.0 else 1.0, 1.0) for s in SERIALS}
        sight = {s: with_hole(4, 0 if hidden else 1, 1).astype(np.int8) for s in SERIALS}
        observations.append(observation(t, disc=disc, sight=sight))
    grip = (*HOLES[4], TOP + 0.02)
    hand = hand_track(times, [(0.0, *DISH, 0.1), (4.0, *grip), (4.3, *grip), (6.0, *DISH, 0.1), (8.0, *grip), (8.3, *grip), (10.0, *DISH, 0.1),
                              (15.0, *DISH, 0.1)])
    result = analyze(monkeypatch, observations, Skeleton3D(times, [hand], list(SERIALS)))
    (insert,) = result.events
    assert insert.kind == "insert" and insert.confidence == INFERRED
    assert insert.earliest == pytest.approx(1.9) and insert.latest == pytest.approx(12.0)
    assert any("only the time span is known" in flag for flag in insert.flags)
    assert any("out of sight" in reason for reason in result.counts["pegs_placed"].reasons)


INSERTS = [event("insert", 2.0 + n, n) for n in range(9)]
REMOVES = [event("remove", 20.0 + n, n) for n in range(9)]
FETCH, RETURN = reach(1.0, [(1.2, 1.5)]), reach(29.5, [(29.8, 30.0)])


def trial_of(attempt, reaches=(FETCH, RETURN), left_in=(), at_work=False, began_with=(), said=(None, None), no_dish=None, others=(), rim=(),
             next_peg=None):
    inserts, removes = ([e for e in attempt if e.kind == kind] for kind in ("insert", "remove"))
    return nhpt._trial(inserts, removes, list(began_with), list(left_in), at_work, [list(reaches)], [list(rim)], [list(others)], 0.0, 40.0,
                       no_dish, said, 2 * RADIUS, next_peg)


def test_trial_status_follows_what_the_board_and_the_hand_show():
    def status(*args, **kwargs):
        return trial_of(*args, **kwargs)[0].status

    assert status(INSERTS + REMOVES) == "completed"
    assert status(INSERTS + REMOVES, at_work=True) == "completed"  # the last peg was seen going back
    assert status(INSERTS + REMOVES, at_work=True, reaches=[FETCH]) == "recording ended"  # it was not, and a hand is still there
    assert status(INSERTS + REMOVES, reaches=[FETCH]) == "completed"  # board empty and nobody at it
    assert status(INSERTS[:5] + REMOVES[:5]) == "stopped early"
    assert status(INSERTS, left_in=range(9)) == "stopped early"
    assert status(INSERTS, left_in=range(9), at_work=True) == "recording ended"
    assert status(REMOVES, began_with=range(9)) == "completed"
    assert status(INSERTS + REMOVES, at_work=True, reaches=[FETCH], said=(None, 31.0)) == "completed"
    unfinished, *_ = trial_of(INSERTS + REMOVES, at_work=True, reaches=[FETCH])
    assert unfinished.progress == "9 placed, 9 taken out, the last peg not seen back in the dish when the recording ended"


def test_start_and_end_come_with_the_span_in_which_they_lie():
    trial, start_reason, end_reason, unsure = trial_of(INSERTS + REMOVES)
    assert (trial.start, trial.start_span) == (1.2, (1.2, 1.5)) and start_reason is None  # touched between getting down and coming up
    assert (trial.end, trial.end_span) == (29.8, (29.5, 30.1)) and end_reason is None  # let go while the hand was over the dish
    assert unsure == set()


def test_a_hand_that_lingers_at_the_pegs_makes_the_start_an_estimate():
    fumbled = reach(0.2, [(0.4, 0.6), (1.5, 1.8)])  # down at the pegs twice before a peg comes away
    trial, start_reason, _, unsure = trial_of(INSERTS + REMOVES, reaches=[fumbled, RETURN])
    assert trial.start == 0.4 and trial.start_span == (0.4, 1.8) and "at the pegs for 1.4 s" in start_reason
    assert unsure == set()  # one time at the pegs: the first touch is where it began, by the rule of the test


def test_a_first_peg_that_did_not_reach_the_board_still_starts_the_test():
    # The first peg is touched at 1.2 s, carried to the board, brought back and
    # dropped in the dish at 3.0 s. The peg that goes into the first hole, at
    # 7 s, is fetched at 5.0 s.
    placed_late = [event("insert", 7.0 + n, n) for n in range(9)]
    first_try, back, again = reach(1.0, [(1.2, 1.5)]), reach(2.9, [(3.0, 3.2)], went_on=False), reach(4.6, [(5.0, 5.4)])
    trial, start_reason, _, unsure = trial_of(placed_late + REMOVES, reaches=[first_try, back, again, RETURN])
    # The test began with one of the two; the span holds both. What to check is asked for apart from the reason.
    assert trial.start == 1.2 and trial.start_span == (1.2, 5.4) and unsure == {"start"}
    assert "2 times" in start_reason and "at 1.2 s" in start_reason and "Please check" not in start_reason


def test_a_reach_by_a_hand_that_the_tracking_did_not_connect_is_used_and_said_so():
    # The hand that placed the pegs shows no visit to the dish before the first
    # peg went in: until it got to the board it was tracked as another hand, a
    # piece that was never at a hole. A third hand rests beside the dish throughout.
    resting, piece = reach(0.1, [(0.1, 39.0)], tracked_before=False, went_on=False), reach(1.0, [(1.2, 1.5)], left=1.6, went_on=False)
    trial, start_reason, end_reason, unsure = nhpt._trial(INSERTS, REMOVES, [], [], False, [[RETURN]], [[RETURN]], [[resting], [piece]], 0.0, 40.0, None,
                                                          (None, None), 2 * RADIUS, None)
    assert trial.start == 1.2 and "not followed back to the dish" in start_reason and end_reason is None and unsure == {"start"}
    # The same at the end: the last return is on a piece of its own.
    trial, start_reason, end_reason, unsure = nhpt._trial(INSERTS, REMOVES, [], [], False, [[FETCH]], [[FETCH]], [[resting], [RETURN]], 0.0, 40.0, None,
                                                          (None, None), 2 * RADIUS, None)
    assert trial.end == 29.8 and start_reason is None and trial.status == "completed" and unsure == {"end"}
    assert end_reason == ("The hand that took the last peg out was not followed to the dish. The end is taken from a hand seen over the "
                          "dish after that, at 29.8 s.")


def test_a_hand_that_slides_in_low_was_down_before_it_was_over_the_dish():
    times = np.arange(0.0, 4.0, 0.02)
    dish = {"center": DISH, "radius": 0.04, "leave": 0.08}
    beside = (DISH[0] + 0.07, DISH[1])  # 7 cm from the middle of the dish: close to it, not over it
    # Down to a centimeter above the table beside the dish, then along the table into it.
    tips = hand_over(times, [(0.0, *beside, 0.10), (1.0, *beside, 0.01), (2.0, *DISH, 0.01), (2.5, *DISH, 0.01), (3.0, *DISH, 0.10), (4.0, *DISH, 0.10)])
    (stay,) = nhpt.reaches_into_dish(times, tips, dish, HOLES, 0.011)
    assert stay.entered == pytest.approx(1.44, abs=0.03) and stay.tracked_before
    # At the pegs from when the fingertips were within two pegs' thickness of where
    # they ended up: the first peg may lie beside the place where the hand turns.
    assert stay.touches[0][0] == pytest.approx(0.76, abs=0.03)
    # Coming down over the dish itself, they are at the pegs when they get down there.
    tips = hand_over(times, [(0.0, *beside, 0.10), (1.0, *DISH, 0.10), (2.0, *DISH, 0.01), (2.5, *DISH, 0.01), (3.0, *DISH, 0.10), (4.0, *DISH, 0.10)])
    (stay,) = nhpt.reaches_into_dish(times, tips, dish, HOLES, 0.011)
    assert stay.entered < 1.0 and stay.touches[0][0] == pytest.approx(1.76, abs=0.03)


def test_fingertips_first_seen_down_beside_the_dish_may_have_been_there_before():
    times = np.arange(0.0, 4.0, 0.02)
    dish = {"center": DISH, "radius": 0.04, "leave": 0.08}
    beside = (DISH[0] + 0.05, DISH[1])  # 1 cm beyond the reach of the dish, where a peg may lie
    # First tracked at 0.5 s, down beside the dish; then the hand lifts and comes down over it.
    tips = hand_over(times, [(0.0, *beside, 0.01), (1.0, *beside, 0.01), (1.3, *beside, 0.06), (2.0, *DISH, 0.06), (2.5, *DISH, 0.01),
                             (3.0, *DISH, 0.10), (4.0, *DISH, 0.10)])
    tips[times < 0.5] = np.nan
    (stay,) = nhpt.reaches_into_dish(times, tips, dish, HOLES, 0.011)
    assert stay.touches[0][0] == pytest.approx(0.5) and stay.entered > 1.3 and not stay.tracked_before


def test_the_first_touch_may_come_before_the_hand_is_over_the_place_where_it_turns():
    # The first peg lay beside the place where the hand later turned: the
    # fingertips got down 3 cm from it at 0.4 s and came over it at 1.2 s.
    slid_in = reach(1.2, [(0.4, 1.5)])
    trial, start_reason, _, unsure = trial_of(INSERTS + REMOVES, reaches=[slid_in, RETURN])
    assert trial.start == 0.4 and trial.start_span == (0.4, 1.5) and "at the pegs for 1.1 s" in start_reason and unsure == set()
    # First tracked when it was already down there: the touch may have been earlier still.
    unseen = reach(1.2, [(0.4, 1.5)], tracked_before=False)
    assert "already at the pegs when it was first tracked" in trial_of(INSERTS + REMOVES, reaches=[unseen, RETURN])[1]


def test_the_last_peg_comes_back_over_the_dish_or_else_at_its_edge():
    # Counted from where the hand came within the half-way mark to the board, each stay at the dish begins earlier.
    fetch, back = reach(0.8, [(1.1, 1.5)]), reach(29.3, [(29.6, 30.0)])
    trial, *_ = trial_of(INSERTS + REMOVES, rim=[fetch, back])
    assert (trial.end, trial.end_span) == (29.8, (29.5, 30.1))  # over the dish
    # A hand that does not come over the dish with the last peg lets it go at the edge. That is an assumption, and the result says so.
    edge = "The hand came only to the edge of the dish with the last peg, and the peg is taken to have been let go there."
    trial, _, end_reason, unsure = trial_of(INSERTS + REMOVES, reaches=[FETCH], rim=[fetch, back])
    assert (trial.end, trial.end_span, trial.status) == (29.6, (29.3, 30.1), "completed") and end_reason == edge and unsure == set()
    # With what else makes the end unsure.
    resting = reach(29.3, [(29.6, 33.0)], left=33.0, came_down=29.6)
    trial, _, end_reason, _ = trial_of(INSERTS + REMOVES, reaches=[FETCH], rim=[fetch, resting])
    assert end_reason.startswith(edge + " After bringing the last peg, the hand stayed over the dish for 3.4 s.")
    # A hand seen over the dish comes first, even another one: it may be the same hand followed in pieces, whose first
    # piece was lost at the edge of the dish on its way in, before it let the peg go.
    piece = reach(29.7, [(29.9, 30.2)], tracked_before=False)
    trial, _, end_reason, unsure = trial_of(INSERTS + REMOVES, reaches=[FETCH], rim=[fetch, back], others=[piece])
    assert trial.end == 29.9 and "not followed to the dish" in end_reason and unsure == {"end"}


def test_the_first_peg_is_taken_over_the_dish_or_else_at_its_edge():
    fetch, back = reach(0.8, [(1.1, 1.5)]), reach(29.3, [(29.6, 30.0)])
    edge = "The hand came only to the edge of the dish for the first peg, and the first touch is taken from its stay there."
    # Over the dish if the hand came over it, at its edge if it did not.
    trial, start_reason, _, unsure = trial_of(INSERTS + REMOVES, rim=[fetch, back])
    assert (trial.start, trial.start_span, start_reason) == (1.2, (1.2, 1.5), None)
    trial, start_reason, _, unsure = trial_of(INSERTS + REMOVES, reaches=[RETURN], rim=[fetch, back])
    assert (trial.start, trial.start_span, start_reason, unsure) == (1.1, (1.1, 1.5), edge, set())
    # With what else makes the start unsure: two times at the pegs at the edge leave the start to a choice.
    again = reach(1.6, [(1.7, 1.9)])
    trial, start_reason, _, unsure = trial_of(INSERTS + REMOVES, reaches=[RETURN], rim=[fetch, again, back])
    assert trial.start == 1.1 and start_reason.startswith(edge + " The hand went to the pegs 2 times") and unsure == {"start"}
    # Another hand seen over the dish comes first, as for the end.
    piece = reach(0.9, [(1.0, 1.4)], left=1.45, went_on=False)
    trial, start_reason, _, unsure = trial_of(INSERTS + REMOVES, reaches=[RETURN], rim=[fetch, back], others=[piece])
    assert trial.start == 1.0 and "not followed back to the dish" in start_reason and unsure == {"start"}


def test_a_hand_that_stays_over_the_dish_makes_the_end_an_estimate():
    resting = reach(29.5, [(29.8, 33.0)], left=33.0, came_down=29.8)
    trial, _, end_reason, unsure = trial_of(INSERTS + REMOVES, reaches=[FETCH, resting])
    assert trial.end == 29.8 and trial.end_span == (29.5, 33.0) and "stayed over the dish for 3.2 s" in end_reason and unsure == set()
    assert "cannot be told" in end_reason and end_reason.endswith("let go as the hand came down, at the start of that time.")
    untracked = reach(29.5, [(29.5, 30.0)], tracked_before=False)  # first seen when already over the dish
    trial, _, end_reason, _ = trial_of(INSERTS + REMOVES, reaches=[FETCH, untracked])
    assert trial.end_span[0] == REMOVES[-1].latest and "not followed on its way" in end_reason


def test_the_test_ends_when_the_fingertips_come_up_from_the_last_peg():
    fetch = reach(1.0, [(1.2, 1.5)], floor=0.010)
    soon = reach(29.5, [(29.8, 30.0)], left=30.6, came_down=29.8, stayed_at=0.015, lifted=30.1)
    trial, _, end_reason, unsure = trial_of(INSERTS + REMOVES, reaches=[fetch, soon])
    assert trial.end == 30.1 and trial.end_span == (29.5, 30.6) and end_reason is None and unsure == set()
    # More than half a second down at the pegs: the peg may have been let go before, and the score says so.
    trial, _, end_reason, _ = trial_of(INSERTS + REMOVES, reaches=[fetch, replace(soon, lifted=31.0, left=31.2)])
    assert trial.end == 31.0 and end_reason == ("After bringing the last peg, the hand stayed down at the pegs for 1.2 s. The peg is taken "
                                                "to have been let go as the fingertips came up from them, at the end of that time; the "
                                                "cameras cannot tell whether it was let go earlier.")
    # Where that is not seen, the end is the hand coming down, about when a peg let fall from above leaves the fingers;
    # that is said where the hand stayed long enough for it to matter.
    trial, _, end_reason, _ = trial_of(INSERTS + REMOVES, reaches=[fetch, replace(soon, lifted=None, left=31.2)])
    assert trial.end == 29.8 and end_reason == ("After bringing the last peg, the hand stayed over the dish for 1.4 s. When it let go of the "
                                                "peg cannot be told: the hand was lost from sight before its fingertips came up from the "
                                                "pegs. The peg is taken to have been let go as the hand came down, at the start of that "
                                                "time.")
    trial, _, end_reason, _ = trial_of(INSERTS + REMOVES, reaches=[fetch, replace(soon, lifted=None, left=30.2)])
    assert trial.end == 29.8 and end_reason is None
    # A hand that goes from there to put the first peg of another attempt in took that peg from the dish, after it let
    # go of the last one.
    assert trial_of(INSERTS + REMOVES, reaches=[fetch, soon], next_peg=32.0)[0].end == 29.8
    again = reach(31.0, [(31.2, 31.5)], floor=0.010)
    assert trial_of(INSERTS + REMOVES, reaches=[fetch, soon, again], next_peg=32.0)[0].end == 30.1
    # A hand on another track, or this one at the edge of the dish, may have fetched that peg in the meantime.
    assert trial_of(INSERTS + REMOVES, reaches=[fetch, soon], others=[again], next_peg=32.0)[0].end == 30.1
    assert trial_of(INSERTS + REMOVES, reaches=[fetch, soon], rim=[again], next_peg=32.0)[0].end == 30.1
    # How high the pegs lie is read from the stays before the last return: a hand hovering over the dish after the test
    # does not make fingertips that stayed above the pile look as if they had put the peg down.
    above = replace(soon, stayed_at=0.010 + 5 * 2 * RADIUS)
    hovering = [reach(33.0 + 2 * n, [(33.2 + 2 * n, 33.5 + 2 * n)], floor=0.05) for n in range(3)]
    assert trial_of(INSERTS + REMOVES, reaches=[fetch, above, *hovering])[0].end == 29.8
    # Nor do stays of an earlier attempt, or stays in which the fingertips never got down to the pegs.
    earlier = [reach(-6.0 + n, [(-5.8 + n, -5.5 + n)], floor=0.05) for n in range(3)]
    assert trial_of(INSERTS + REMOVES, reaches=[*earlier, fetch, above])[0].end == 29.8
    passing = [Reach(11.0 + n, 11.5 + n, 11.2 + n, [], True, True, False, floor=0.05) for n in range(3)]
    assert trial_of(INSERTS + REMOVES, reaches=[fetch, *passing, above])[0].end == 29.8
    # A hand that came by a detour is reported as reaching the dish when it came down there, not when it let go.
    trial, _, end_reason, _ = trial_of(INSERTS + REMOVES, reaches=[fetch, replace(soon, detour=True, lifted=31.0, left=31.2)])
    assert trial.end == 31.0 and "before it came to the dish, at 29.8 s." in end_reason


def test_a_last_peg_taken_out_unseen_went_back_on_the_last_return():
    # Hole 8 was last seen holding its peg at 26 s and first seen open at 30.5 s;
    # the peg of hole 7 came out, seen, at 27 s. The hand went to the dish at 27.5 s
    # and again at 29.5 s.
    unseen = Event("remove", 28.25, 26.0, 30.5, site=8, confidence=INFERRED, evidence={"hand_index": 0, "timed_by": "the middle of the time span"})
    removes = REMOVES[:7] + [event("remove", 27.0, 7), unseen]
    seventh, last = reach(27.5, [(27.8, 28.0)]), reach(29.5, [(29.8, 30.0)])
    assert nhpt.last_return([FETCH, seventh, last], removes, 40.0) == (last, unseen)
    trial, _, end_reason, _ = trial_of(INSERTS + removes, reaches=[FETCH, seventh, last])
    assert trial.end == 29.8 and trial.status == "completed" and "came out unseen" in end_reason
    # Seen coming out, a peg goes back on the first return after it.
    assert nhpt.last_return([FETCH, seventh, last], removes[:8], 40.0) == (seventh, None)
    # The hole was seen open only after the hand had gone: the stay it was in then.
    late = Event("remove", 28.25, 26.0, 33.0, site=8, confidence=INFERRED, evidence={"hand_index": 0, "timed_by": "the middle of the time span"})
    assert nhpt.last_return([FETCH, seventh, last], removes[:8] + [late], 40.0) == (last, late)
    assert nhpt.last_return([FETCH], removes[:8] + [late], 40.0) == (None, late)
    # A removal out of sight that was over before another one was seen is not the last.
    early = Event("remove", 25.0, 24.0, 26.5, site=8, confidence=INFERRED, evidence={"hand_index": 0, "timed_by": "the middle of the time span"})
    assert nhpt.last_return([FETCH, seventh, last], removes[:8] + [early], 40.0) == (seventh, None)


def test_the_last_peg_is_the_one_that_came_out_last_not_the_one_seen_gone_last():
    # Hole 3 lies behind the peg of hole 0 for the one camera. Its peg came out at
    # 23.5 s (the hand was at it then, and went to the dish), but its mouth showed
    # only when the peg of hole 0 had come out too, at 28 s. The test ends with
    # the return of that last peg, at 30 s.
    hidden = Event("remove", 23.5, 21.7, 28.2, site=3, evidence={"hand_index": 0, "timed_by": "the fingers at the hole"})
    last_out = Event("remove", 28.0, 26.3, 28.05, site=0, evidence={"hand_index": 0, "timed_by": "the fingers at the hole"})
    removes = [event("remove", 10.0 + n, hole) for n, hole in enumerate((1, 2, 4, 5, 6, 7, 8))] + [hidden, last_out]
    earlier, final = reach(24.3, [(24.5, 24.8)]), reach(29.8, [(30.0, 30.3)])
    assert nhpt.last_return([FETCH, earlier, final], removes, 40.0) == (final, None)
    trial, *_ = trial_of(INSERTS + removes, reaches=[FETCH, earlier, final])
    assert trial.end == 30.0 and trial.status == "completed"


def test_without_a_dish_the_reason_is_passed_on():
    trial, start_reason, end_reason, _ = trial_of(INSERTS + REMOVES, reaches=[], no_dish="No hand was tracked.")
    assert trial.start is None and trial.end is None and start_reason == end_reason == "No hand was tracked."


def test_the_score_is_withheld_unless_the_test_was_seen_through():
    done = Trial(1.5, 25.5, status="completed", progress="9 placed, 9 taken out")
    assert nhpt._outcome(done, [], [], set(), [], INSERTS).value == pytest.approx(24.0)
    assert nhpt._outcome(done, [], [], set(), [], INSERTS).status == MEASURED
    doubtful = nhpt._outcome(done, [], ["The hand stayed."], set(), [], INSERTS)
    assert doubtful.value == pytest.approx(24.0) and doubtful.status == ESTIMATED and doubtful.reasons == ["The hand stayed."]
    early = Trial(1.5, 14.0, status="stopped early", progress="5 placed, 5 taken out")
    unseen = nhpt._outcome(early, [], [], set(), [], INSERTS[:5])
    assert unseen.value is None and unseen.status == UNAVAILABLE
    assert unseen.reasons == ["The test was not seen through to its end: 5 placed, 5 taken out."]
    said = Trial(1.5, 14.0, start_source="clinician", end_source="clinician", status="stopped early", progress="5 placed, 5 taken out")
    by_hand = nhpt._outcome(said, [], [], set(), [], INSERTS[:5])
    assert by_hand.value == pytest.approx(12.5) and by_hand.status == ESTIMATED and "5 placed, 5 taken out" in by_hand.reasons[0]
    endless = Trial(1.5, None, status="completed", progress="9 placed, 9 taken out")
    assert nhpt._outcome(endless, ["The hand lingered."], ["not seen"], set(), [], INSERTS).reasons == ["not seen"]


def test_the_placing_time_is_as_sure_as_the_moment_the_last_peg_went_in():
    trial = Trial(1.0, None)
    timed = nhpt._placing_time(trial, [], False, INSERTS, [])  # the ninth hole was seen changing at 10 s
    assert timed.value == pytest.approx(9.0) and timed.status == MEASURED and timed.reasons == []

    def out_of_sight(earliest, latest):
        hidden = Event("insert", 0.5 * (earliest + latest), earliest, latest, site=3, confidence=INFERRED,
                       evidence={"hand_index": 0, "timed_by": "the middle of the time span"})
        return nhpt._placing_time(trial, [], False, sorted(INSERTS[:3] + [hidden] + INSERTS[4:], key=lambda e: e.time), [])

    # A peg that went in out of sight, some time before the one seen going in last: it changes nothing.
    assert out_of_sight(4.0, 8.0).status == MEASURED
    # One that may have gone in after it: the board was full between 9.8 s, when
    # the hole seen changing was last empty, and 11.2 s.
    later = out_of_sight(4.0, 11.2)
    assert later.value == pytest.approx(9.0) and later.status == ESTIMATED and "only to within 1.4 s" in later.reasons[0]
    # Open by more than a person reading the video would leave it: not to be relied on.
    wide = out_of_sight(4.0, 16.0)
    assert wide.value == pytest.approx(9.0) and wide.status == UNRELIABLE and "only to within 6.2 s" in wide.reasons[0]
    # A hidden insertion whose guessed time is the latest of all is taken as the ninth, within its span.
    last = out_of_sight(9.0, 17.0)
    assert last.value == pytest.approx(12.0) and last.status == UNRELIABLE and "only to within 7.2 s" in last.reasons[0]
    # A peg timed by the fingers leaving it, and seen standing free only seconds later
    # because the hand stayed about the board: it went in as the fingers left it.
    held_on = Event("insert", 10.0, 6.0, 13.0, site=8, evidence={"hand_index": 0, "timed_by": "the fingers leaving the peg in the hole"})
    lingered = nhpt._placing_time(trial, [], False, INSERTS[:8] + [held_on], [])
    assert lingered.value == pytest.approx(9.0) and lingered.status == MEASURED and lingered.reasons == []
    # The board was full no earlier than that, whatever else is known less well.
    earlier = Event("insert", 9.0, 8.0, 12.0, site=7, confidence=INFERRED, evidence={"hand_index": 0, "timed_by": "the middle of the time span"})
    later = nhpt._placing_time(trial, [], False, sorted(INSERTS[:7] + [earlier, held_on], key=lambda e: e.time), [])
    assert later.value == pytest.approx(9.0) and later.status == ESTIMATED and "only to within 2.0 s" in later.reasons[0]
    # A start that rests on a choice makes every time counted from it unsure.
    assert nhpt._placing_time(trial, ["The hand went to the pegs 2 times."], True, INSERTS, []).status == UNRELIABLE
    assert nhpt._placing_time(trial, ["The hand lingered."], False, INSERTS, []).status == ESTIMATED
    assert nhpt._placing_time(Trial(None, None), ["Pegs were already in."], False, INSERTS, []).reasons == ["Pegs were already in."]


def test_a_score_that_rests_on_a_choice_the_cameras_could_not_make_is_not_to_be_relied_on():
    done = Trial(1.5, 25.5, status="completed", progress="9 placed, 9 taken out")
    chosen = nhpt._outcome(done, ["The hand went to the pegs 2 times."], [], {"start"}, [], INSERTS)
    assert chosen.value == pytest.approx(24.0) and chosen.status == UNRELIABLE and chosen.reasons == ["The hand went to the pegs 2 times."]


def test_an_unreliable_time_gives_first_what_makes_it_so():
    # The app shows an unreliable value with its first reason on one line.
    trial = Trial(1.0, None)
    hidden = Event("insert", 10.0, 6.0, 13.0, site=8, confidence=INFERRED, evidence={"hand_index": 0, "timed_by": "the middle of the time span"})
    lingered = nhpt._placing_time(trial, ["The hand lingered."], False, INSERTS[:8] + [hidden], [])
    assert lingered.status == UNRELIABLE
    assert lingered.reasons == ["The moment the ninth peg went in is known only to within 4.2 s.", "The hand lingered."]
    chosen = nhpt._placing_time(trial, ["The hand went to the pegs 2 times."], True, INSERTS[:8] + [hidden], [])
    assert chosen.reasons[0] == "The hand went to the pegs 2 times."
    # An estimate lists its reasons in the order of the test: the start, then the ninth peg.
    soon = nhpt._placing_time(trial, ["The hand lingered."], False, INSERTS[:8] + [replace(hidden, earliest=8.8, latest=10.2)], [])
    assert soon.status == ESTIMATED
    assert soon.reasons == ["The hand lingered.", "The moment the ninth peg went in is known only to within 1.4 s."]
    done = Trial(1.5, 25.5, status="completed", progress="9 placed, 9 taken out")
    ended = nhpt._outcome(done, ["The hand lingered."], ["The hand was not followed to the dish."], {"end"}, [], INSERTS)
    assert ended.status == UNRELIABLE and ended.reasons == ["The hand was not followed to the dish.", "The hand lingered."]
    # Where both rest on a choice, either reason makes it so, and the start comes first.
    both = nhpt._outcome(done, ["The hand went to the pegs 2 times."], ["The hand was not followed to the dish."], {"start", "end"}, [], INSERTS)
    assert both.status == UNRELIABLE and both.reasons == ["The hand went to the pegs 2 times.", "The hand was not followed to the dish."]


def test_a_score_timed_by_a_hand_that_one_camera_saw_is_an_estimate():
    done = Trial(1.5, 25.5, status="completed", progress="9 placed, 9 taken out")
    alone = "Only one camera saw the hand at the dish when the test started and ended, so that could not be checked against a second view."
    single = nhpt._outcome(done, [], [], set(), [alone], INSERTS)
    assert single.value == pytest.approx(24.0) and single.status == ESTIMATED and single.reasons == [alone]
