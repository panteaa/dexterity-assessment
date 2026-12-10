"""Table plane fitting on synthetic scenes with a known answer."""

import numpy as np
import pytest

from ue_assess.geometry.plane import depth_noise_m, fit_table_plane


def _scene(rng, normal, d, n_table=6000, clutter=2500, noise=0.002):
    """A tilted table seen from above, plus a far wall and a box standing on the table."""
    normal = normal / np.linalg.norm(normal)
    # Two directions spanning the table surface.
    a = np.cross(normal, [1.0, 0.0, 0.0])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    origin = -d * normal
    uv = rng.uniform(-0.45, 0.45, size=(n_table, 2))
    table = origin + uv[:, :1] * a + uv[:, 1:] * b + rng.normal(0, noise, (n_table, 1)) * normal
    box_uv = rng.uniform(-0.08, 0.08, size=(clutter, 2))
    box = origin + box_uv[:, :1] * a + box_uv[:, 1:] * b + rng.uniform(0.01, 0.08, (clutter, 1)) * normal
    wall = np.column_stack([rng.uniform(-1, 1, clutter), rng.uniform(-1, 0, clutter), np.full(clutter, 1.7)])
    return np.vstack([table, box, wall])


def test_recovers_a_tilted_table_among_clutter():
    rng = np.random.default_rng(0)
    true_normal = np.array([-0.13, -0.79, -0.60])
    points = _scene(rng, true_normal, 0.45)
    plane, report = fit_table_plane(points)
    true_normal /= np.linalg.norm(true_normal)
    angle = np.degrees(np.arccos(np.clip(plane.normal @ true_normal, -1, 1)))
    assert angle < 0.3
    assert plane.d == pytest.approx(0.45, abs=0.002)
    # The foot of the box lies inside the noise band, so the residual is a little
    # above the 2 mm that was simulated for the bare table.
    assert report["rms_mm"] < 6.0


def test_normal_points_toward_the_camera():
    rng = np.random.default_rng(1)
    plane, _ = fit_table_plane(_scene(rng, np.array([0.3, -0.8, -0.5]), 0.5))
    # The camera sits at the origin, above the table: its height above the plane is d.
    assert plane.d > 0


def _small_table_before_a_wall(rng):
    """A table that fills less of the view than the wall behind it, and a hand working on the table."""
    normal = np.array([0.0, -0.8, -0.6])
    points = _scene(rng, normal, 0.45, n_table=3000, clutter=300)
    wall = np.column_stack([rng.uniform(-1, 1, 9000), rng.uniform(-1, 0.4, 9000), 1.5 + rng.normal(0, 0.004, 9000)])
    on_table = -0.45 * normal + rng.uniform(-0.15, 0.15, (200, 1)) * np.array([1.0, 0.0, 0.0])
    hand = on_table + rng.uniform(0.03, 0.25, (200, 1)) * normal
    return np.vstack([points, wall]), hand, normal


def test_the_table_is_the_surface_the_hand_works_on_not_the_largest_one():
    points, hand, normal = _small_table_before_a_wall(np.random.default_rng(3))
    # Judged by size alone, the wall wins.
    largest, report = fit_table_plane(points)
    assert abs(largest.normal[2]) > 0.99 and report["confirmed_by_hand"] is None
    plane, report = fit_table_plane(points, hand_points=hand)
    assert np.degrees(np.arccos(np.clip(plane.normal @ normal, -1, 1))) < 0.5 and plane.d == pytest.approx(0.45, abs=0.003)
    assert report["confirmed_by_hand"] is True and report["surfaces_considered"] >= 2


def test_a_hand_that_works_on_none_of_the_surfaces_is_reported_and_the_largest_kept():
    points, hand, normal = _small_table_before_a_wall(np.random.default_rng(4))
    # The same hand half a meter above the table: neither the table nor the wall is where it works.
    plane, report = fit_table_plane(points, hand_points=hand + 0.5 * normal)
    assert report["confirmed_by_hand"] is False and abs(plane.normal[2]) > 0.99


def test_a_hand_that_also_rests_in_the_lap_still_shows_which_surface_is_the_table():
    points, hand, normal = _small_table_before_a_wall(np.random.default_rng(6))
    # Two thirds of the time the hand lies in the lap, 5 to 10 cm below the level of the table.
    in_lap = hand[:130] - (hand[:130] @ normal + 0.45)[:, None] * normal - np.linspace(0.05, 0.10, 130)[:, None] * normal
    plane, report = fit_table_plane(points, hand_points=np.vstack([in_lap, hand[130:]]))
    assert report["confirmed_by_hand"] is True and plane.d == pytest.approx(0.45, abs=0.003)


def test_a_few_hand_positions_decide_nothing():
    points, hand, _ = _small_table_before_a_wall(np.random.default_rng(5))
    plane, report = fit_table_plane(points, hand_points=hand[:10])
    assert report["confirmed_by_hand"] is None and abs(plane.normal[2]) > 0.99


def test_the_hand_only_confirms_a_table_that_is_the_largest_surface_anyway():
    rng = np.random.default_rng(0)
    normal = np.array([-0.13, -0.79, -0.60]) / np.linalg.norm([-0.13, -0.79, -0.60])
    points = _scene(rng, normal, 0.45)
    hand = -0.45 * normal + rng.uniform(0.03, 0.2, (100, 1)) * normal
    alone, _ = fit_table_plane(points)
    confirmed, report = fit_table_plane(points, hand_points=hand)
    assert report["confirmed_by_hand"] is True
    assert np.array_equal(alone.normal, confirmed.normal) and alone.d == confirmed.d


def test_too_little_data_is_an_error_not_a_guess():
    with pytest.raises(ValueError):
        fit_table_plane(np.random.default_rng(0).normal(size=(50, 3)))


def test_depth_noise_grows_with_the_square_of_range():
    assert depth_noise_m(1.0) == pytest.approx(4 * depth_noise_m(0.5))
    # Around 3.8 mm at one meter for a D435 at 848x480.
    assert 0.003 < depth_noise_m(1.0) < 0.005
