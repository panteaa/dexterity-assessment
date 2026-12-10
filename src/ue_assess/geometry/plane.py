"""Find the table top in a depth point cloud.

The table is the one large flat surface every recording is guaranteed to contain,
and both cameras see it. It anchors the world frame (the table normal is "up") and
supplies a metric constraint for the camera-to-camera calibration. It need not be
the largest flat surface in view, so it is distinguished from walls and the floor
by the hand, which works on it.

A plane is stored as a unit normal ``n`` and offset ``d`` with ``n . p + d = 0`` for
points on the plane. The normal always points from the table toward the camera that
observed it, i.e. up out of the table top.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Plane:
    normal: np.ndarray
    d: float

    def to_dict(self) -> dict:
        return {"normal": self.normal.tolist(), "d": self.d}

    @classmethod
    def from_dict(cls, d: dict) -> "Plane":
        return cls(np.asarray(d["normal"], dtype=float), float(d["d"]))


def depth_noise_m(z: np.ndarray | float, focal_px: float = 425.0, baseline_m: float = 0.05, subpixel: float = 0.10) -> np.ndarray:
    """Expected RMS depth error of a D400-series stereo camera at range ``z``.

    Intel's published model: error = z^2 * subpixel / (focal * baseline). The default
    focal length and baseline are those of a D435 at 848x480. A subpixel error of
    0.10 px reproduces the scatter of our own table-top depth readings (0.09 to
    0.11 px across the two cameras); Intel's guidance is under 0.1 px on a well-textured target.
    """
    return np.asarray(z, dtype=float) ** 2 * subpixel / (focal_px * baseline_m)


def _fit_least_squares(points: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, float]:
    centroid = (weights[:, None] * points).sum(axis=0) / weights.sum()
    # The plane normal is the direction of least (weighted) variance.
    _, _, vt = np.linalg.svd((points - centroid) * np.sqrt(weights)[:, None], full_matrices=False)
    normal = vt[2]
    return normal, float(-normal @ centroid)


def _refine(points: np.ndarray, normal: np.ndarray, d: float, rounds: int = 5) -> tuple[np.ndarray, float]:
    """Polish a plane fit, trusting each point according to its expected depth noise.

    Depth noise grows with the square of range, so far points are several times
    noisier than near ones; weighting them equally lets the far edge of the table
    tip the plane. Each point's residual is scaled by the noise expected at its
    range, points beyond four such units are left out (objects standing on the
    table), and the rest get Huber weights so that the foot of an object, which
    lies inside the noise band on one side only, pulls less.
    """
    for _ in range(rounds):
        sigma = np.maximum(depth_noise_m(points[:, 2]), 0.001)
        scaled = (points @ normal + d) / sigma
        keep = np.abs(scaled) < 4.0
        if keep.sum() < 100:
            break
        huber = np.minimum(1.0, 1.5 / np.maximum(np.abs(scaled[keep]), 1e-9))
        normal, d = _fit_least_squares(points[keep], huber / sigma[keep] ** 2)
        if d < 0:
            normal, d = -normal, -d
    return normal, d


# A flat surface is considered for the table if it holds at least this share of the
# depth points in range. The top of a pegboard is flat too, but takes up one or two
# percent of the picture.
MIN_SURFACE_SHARE = 0.03
# How many flat surfaces are looked at: the table, a wall, the floor, and one more.
MAX_SURFACES = 4
# A hand that works at a table is close above it. Holding a peg or a block that
# rests on the table or on the apparatus, the palm is within a hand's length of the
# table top (0.2 m for a large adult hand) plus the height of the apparatus (pegs in
# a pegboard and the heap in a box of blocks reach about 0.08 m). A wall behind the
# table or the floor under it is never that close to the hand.
HAND_WORKS_WITHIN_M = 0.3
# Depth at the rim of a hand sometimes reads the table behind it, which puts a palm
# point on the table or, with depth noise, just under it.
HAND_ON_SURFACE_M = 0.03
# The hand counts as working on a surface when at least this share of its positions
# lie that close above it. Not all of them do: a hand also rests in the lap, below
# the edge of the table, or is held in the air, at times for most of a recording.
# In the six camera views of the demo recordings the share was 0.96 to 1.00 for
# the table. The threshold is set far below that to allow for such stretches. A
# wall or the floor is not within reach of the hand at all (HAND_WORKS_WITHIN_M).
WORKING_SHARE = 0.2
# With fewer hand positions than this the hand says nothing about the table.
MIN_HAND_POINTS = 50


def _flat_surfaces(sample: np.ndarray, band: np.ndarray, rng: np.random.Generator, iterations: int) -> list[tuple[np.ndarray, float]]:
    """The largest flat surfaces among the points, largest first, as (normal, d) facing the camera.

    Each is found by trying planes through three random points and keeping the one
    with the most points inside the noise band; its points are then set aside and
    the next surface is looked for among the rest.
    """
    found = []
    left = np.ones(len(sample), dtype=bool)
    while len(found) < MAX_SURFACES and left.sum() >= 3:
        pool, pool_band = sample[left], band[left]
        best_count, best = -1, None
        for _ in range(iterations):
            tri = pool[rng.choice(len(pool), size=3, replace=False)]
            normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
            length = np.linalg.norm(normal)
            if length < 1e-9:
                continue
            normal /= length
            d = -normal @ tri[0]
            count = int((np.abs(pool @ normal + d) < pool_band).sum())
            if count > best_count:
                best_count, best = count, (normal, d)
        if best is None or best_count < MIN_SURFACE_SHARE * len(sample):
            break
        normal, d = best
        if d < 0:  # face the camera, which looks at the surface from the origin
            normal, d = -normal, -d
        found.append((normal, float(d)))
        left &= np.abs(sample @ normal + d) >= band
    return found


def hand_works_on(normal: np.ndarray, d: float, hand_points: np.ndarray) -> bool:
    """Whether the hand positions (N, 3) are those of a hand working on this surface."""
    height = hand_points @ normal + d
    return float(((height >= -HAND_ON_SURFACE_M) & (height <= HAND_WORKS_WITHIN_M)).mean()) >= WORKING_SHARE


def fit_table_plane(
    points: np.ndarray,
    *,
    hand_points: np.ndarray | None = None,
    max_range_m: float = 1.8,
    iterations: int = 400,
    seed: int = 0,
) -> tuple[Plane, dict]:
    """Fit the table plane to a point cloud given in a camera frame.

    ``points`` is (N, 3) in meters with the camera at the origin looking along +z.
    ``hand_points`` are positions of the hand in the same frame, if any are known.

    The cloud usually also contains walls, the floor, a person and the test
    apparatus, and the table is not always the largest flat surface among them: a
    wall close behind a small table can fill more of the picture. The table is
    therefore taken to be the largest flat surface within ``max_range_m`` of the
    camera that the hand works on. Without hand positions, or with fewer than
    MIN_HAND_POINTS of them, it is the largest flat surface in that range. The
    choice is refined by weighted least squares on the points near it.

    Returns the plane and a small report: inlier count and fraction, RMS residual
    in millimeters, the number of points used, how many flat surfaces were
    considered, and ``confirmed_by_hand``: True when the hand works on the chosen
    surface, False when hand positions were given and it works on none of the
    surfaces (the largest is then returned, since there is no better choice), None
    when there were too few hand positions to judge by.
    """
    points = np.asarray(points, dtype=float)
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > 0) & (points[:, 2] < max_range_m)]
    if len(points) < 500:
        raise ValueError("too few depth points within range to find the table")

    rng = np.random.default_rng(seed)
    sample = points[rng.choice(len(points), size=min(len(points), 20000), replace=False)]
    # Depth noise grows with the square of range, so the inlier band has to as well.
    # Three sigma, with a floor of 4 mm for the residual unevenness of a real table.
    band = np.maximum(0.004, 3.0 * depth_noise_m(sample[:, 2]))
    surfaces = _flat_surfaces(sample, band, rng, iterations)
    if not surfaces:
        raise ValueError("could not find any flat surface in the depth data")

    normal, d = surfaces[0]
    confirmed = None
    if hand_points is not None and len(hand_points) >= MIN_HAND_POINTS:
        worked_on = [surface for surface in surfaces if hand_works_on(*surface, hand_points)]
        confirmed = bool(worked_on)
        if worked_on:
            normal, d = worked_on[0]
    # A generator of its own for the points the fit is polished on, so that the
    # result does not depend on how many surfaces were looked at before.
    few = points if len(points) <= 200000 else points[np.random.default_rng(seed + 1).choice(len(points), 200000, replace=False)]
    normal, d = _refine(few, normal, d)

    all_band = np.maximum(0.004, 3.0 * depth_noise_m(points[:, 2]))
    residual = points @ normal + d
    inliers = np.abs(residual) < all_band
    report = {
        "inliers": int(inliers.sum()),
        "inlier_fraction": float(inliers.mean()),
        "rms_mm": float(np.sqrt(np.mean(residual[inliers] ** 2)) * 1000.0),
        "points_used": int(len(points)),
        "surfaces_considered": len(surfaces),
        "confirmed_by_hand": confirmed,
    }
    return Plane(normal, float(d)), report
