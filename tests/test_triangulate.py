"""Ray intersection against configurations whose answer follows from plain geometry."""

import numpy as np
import pytest

from ue_assess.geometry.triangulate import closest_point_to_rays, position_sd

# Two cameras a meter apart, as in the demo rig, and a third above them.
CENTERS = np.array([[0.0, 0.0, 0.45], [0.86, 0.56, 0.46], [0.4, -0.5, 0.9]])


def rays_to(points: np.ndarray, centers: np.ndarray = CENTERS) -> tuple[np.ndarray, np.ndarray]:
    """Origins and directions (views, N, 3) of the rays from each center to each point."""
    origins = np.broadcast_to(centers[:, None, :], (len(centers), len(points), 3))
    return origins, points[None] - origins


def test_rays_that_meet_give_their_meeting_point():
    rng = np.random.default_rng(0)
    points = rng.uniform([0.3, -0.2, 0.0], [0.8, 0.2, 0.3], size=(200, 3))
    for views in (2, 3):
        origins, directions = rays_to(points, CENTERS[:views])
        # Directions of any length must do: scale each ray differently.
        directions = directions * rng.uniform(0.1, 20.0, size=(views, len(points), 1))
        found, miss = closest_point_to_rays(origins, directions)
        assert found == pytest.approx(points, abs=1e-9)
        assert miss == pytest.approx(0.0, abs=1e-9)


def test_rays_that_miss_give_the_middle_of_the_gap_and_half_its_width():
    # One ray along x through the origin, one along y passing 30 mm above it:
    # the shortest link between them is the stretch of the z axis from 0 to 0.03.
    origins = np.array([[[-1.0, 0.0, 0.0]], [[0.0, -2.0, 0.03]]])
    directions = np.array([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]])
    found, miss = closest_point_to_rays(origins, directions)
    assert found[0] == pytest.approx([0.0, 0.0, 0.015], abs=1e-12)
    assert miss[0] == pytest.approx(0.015, abs=1e-12)


def test_weights_pull_the_point_toward_the_heavier_ray():
    origins = np.array([[[-1.0, 0.0, 0.0]], [[0.0, -2.0, 0.03]]])
    directions = np.array([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]])
    found, miss = closest_point_to_rays(origins, directions, weights=np.array([[3.0], [1.0]]))
    # Minimizing 3 a^2 + (0.03 - a)^2 puts the point a quarter of the way up the gap.
    assert found[0] == pytest.approx([0.0, 0.0, 0.0075], abs=1e-12)
    # Weighted RMS of the two distances: sqrt((3 * 0.0075^2 + 0.0225^2) / 4).
    assert miss[0] == pytest.approx(0.03 * np.sqrt(3.0) / 4.0, abs=1e-12)


def test_a_view_with_zero_weight_is_left_out():
    rng = np.random.default_rng(1)
    points = rng.uniform([0.3, -0.2, 0.0], [0.8, 0.2, 0.3], size=(20, 3))
    origins, directions = rays_to(points)
    directions[2] += 0.2  # the third camera looks somewhere else entirely
    weights = np.ones((3, len(points)))
    weights[2] = 0.0
    found, miss = closest_point_to_rays(origins, directions, weights)
    assert found == pytest.approx(points, abs=1e-9)
    assert miss == pytest.approx(0.0, abs=1e-9)


def test_parallel_rays_have_no_answer():
    origins = np.array([[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]]])
    directions = np.array([[[0.0, 0.3, 1.0]], [[0.0, 0.3, 1.0]]])
    found, miss = closest_point_to_rays(origins, directions)
    assert np.isnan(found).all() and np.isnan(miss).all()
    # Two rays along the same line are no better.
    found, miss = closest_point_to_rays(np.array([[[0.0, 0.0, 0.0]], [[0.0, 0.0, 1.0]]]), np.array([[[0.0, 0.0, 1.0]], [[0.0, 0.0, 2.0]]]))
    assert np.isnan(found).all() and np.isnan(miss).all()


def test_fewer_than_two_usable_rays_have_no_answer():
    points = np.array([[0.5, 0.0, 0.1], [0.6, 0.1, 0.05], [0.4, -0.1, 0.2], [0.5, 0.1, 0.1]])
    origins, directions = rays_to(points, CENTERS[:2])
    directions = directions.copy()
    weights = np.ones((2, 4))
    directions[1, 0] = np.nan  # the second camera did not see the first point
    weights[0, 1] = 0.0  # the first camera's view of the second point is switched off
    directions[0, 2] = 0.0  # a ray without a direction
    found, miss = closest_point_to_rays(origins, directions, weights)
    assert np.isnan(found[:3]).all() and np.isnan(miss[:3]).all()
    assert found[3] == pytest.approx(points[3], abs=1e-9)
    # A single camera never fixes a point.
    found, miss = closest_point_to_rays(origins[:1], directions[:1])
    assert np.isnan(found).all() and np.isnan(miss).all()


def test_many_points_keep_their_shape():
    points = np.random.default_rng(2).uniform([0.3, -0.2, 0.0], [0.8, 0.2, 0.3], size=(6, 21, 3))
    origins = np.broadcast_to(CENTERS[:2, None, None, :], (2, 6, 21, 3))
    found, miss = closest_point_to_rays(origins, points[None] - origins)
    assert found.shape == (6, 21, 3) and miss.shape == (6, 21)
    assert found == pytest.approx(points, abs=1e-9)


def test_a_single_point_needs_no_extra_dimension():
    found, miss = closest_point_to_rays(CENTERS[:2], np.array([0.5, 0.0, 0.1]) - CENTERS[:2])
    assert found == pytest.approx([0.5, 0.0, 0.1], abs=1e-9)
    assert miss == pytest.approx(0.0, abs=1e-9)


def two_views_at(angle_deg: float, distance: float = 0.8) -> np.ndarray:
    """Two camera centers at ``distance`` from the origin whose lines of sight to it are ``angle_deg`` apart."""
    half = np.radians(angle_deg) / 2.0
    return distance * np.array([[np.sin(half), 0.0, np.cos(half)], [-np.sin(half), 0.0, np.cos(half)]])


def test_position_sd_matches_the_two_view_formula():
    # Each view fixes the point to s = distance * pixel_sd / focal across its line of
    # sight and not at all along it. For two such views an angle a apart, the variance
    # is s^2 / 2 at right angles to both lines of sight and s^2 / (1 -+ cos a) in their
    # plane, so the mean over the three axes is s^2 (2 / sin^2 a + 1/2) / 3.
    pixel_sd, focal, distance = 1.5, 606.0, 0.8
    s = distance * pixel_sd / focal
    for angle in (96.0, 60.0, 20.0):
        got = position_sd(two_views_at(angle, distance), np.zeros((1, 3)), np.full(2, pixel_sd), np.full(2, focal))
        assert got[0] == pytest.approx(s * np.sqrt((2.0 / np.sin(np.radians(angle)) ** 2 + 0.5) / 3.0), rel=1e-9)


def test_position_sd_grows_as_the_views_become_parallel():
    angles = [90.0, 60.0, 30.0, 10.0, 3.0, 1.0]
    sd = [position_sd(two_views_at(a), np.zeros((1, 3)), np.full(2, 1.5), np.full(2, 606.0))[0] for a in angles]
    assert all(later > earlier for earlier, later in zip(sd, sd[1:]))
    # With the views at right angles, 1.5 px of keypoint noise is under 2 mm at this range; one degree apart, 9 cm.
    assert sd[0] < 0.002 and sd[-1] > 0.09


def test_position_sd_scales_with_pixel_noise_and_range_and_needs_two_views():
    centers = two_views_at(96.0)
    point = np.zeros((1, 3))
    base = position_sd(centers, point, np.full(2, 1.0), np.full(2, 600.0))[0]
    assert position_sd(centers, point, np.full(2, 3.0), np.full(2, 600.0))[0] == pytest.approx(3.0 * base)
    assert position_sd(centers, point, np.full(2, 1.0), np.full(2, 1200.0))[0] == pytest.approx(base / 2.0)
    assert position_sd(2.0 * centers, point, np.full(2, 1.0), np.full(2, 600.0))[0] == pytest.approx(2.0 * base)
    assert np.isnan(position_sd(centers[:1], point, np.ones(1), np.full(1, 600.0))[0])
    assert np.isnan(position_sd(centers, np.full((1, 3), np.nan), np.ones(2), np.full(2, 600.0))[0])
