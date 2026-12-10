"""Intersect viewing rays from several cameras into 3D points.

A keypoint seen in an image fixes a ray from that camera's center. Rays from two
cameras never meet exactly, so the point is taken where the rays pass closest:
the position that minimizes the weighted squared distance to all of them. How far
the rays miss each other (the "ray gap") is kept, because it is the most direct
sign that the two cameras were not looking at the same thing.
"""

from __future__ import annotations

import numpy as np


def closest_point_to_rays(origins: np.ndarray, directions: np.ndarray, weights: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares point nearest to a set of rays, for many points at once.

    ``origins`` and ``directions`` are (views, ..., 3), all in one common frame;
    directions need not be unit length. ``weights`` is (views, ...) and may be zero
    to leave a view out. Returns ``(points, rms)`` where ``points`` is (..., 3) and
    ``rms`` is the weighted RMS distance from each point to its rays, in the same
    units as the origins. Points with fewer than two usable rays, or with rays so
    nearly parallel that the intersection is undefined, come back as NaN.
    """
    origins = np.asarray(origins, dtype=float)
    directions = np.asarray(directions, dtype=float)
    if directions.ndim == 2:
        # One point: (views, 3). Work on a batch of one and unwrap the answer.
        w = None if weights is None else np.asarray(weights, dtype=float)[:, None]
        points, rms = closest_point_to_rays(origins[:, None, :], directions[:, None, :], w)
        return points[0], rms[0]
    norm = np.linalg.norm(directions, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        d = directions / norm
    usable = np.isfinite(d).all(-1) & np.isfinite(origins).all(-1)
    w = np.ones(d.shape[:-1]) if weights is None else np.asarray(weights, dtype=float)
    w = np.where(usable, w, 0.0)
    d = np.where(usable[..., None], d, 0.0)
    o = np.where(usable[..., None], origins, 0.0)

    # For one ray the squared distance of x is (x - o)^T (I - d d^T) (x - o).
    # Summing over rays gives a 3x3 linear system per point.
    P = np.eye(3) - d[..., :, None] * d[..., None, :]  # (views, ..., 3, 3)
    A = (w[..., None, None] * P).sum(axis=0)
    b = (w[..., None, None] * P @ o[..., None]).sum(axis=0)[..., 0]

    enough = (w > 0).sum(axis=0) >= 2
    # The smallest eigenvalue of A falls to zero as the rays become parallel.
    well_posed = enough & (np.linalg.eigvalsh(np.where(enough[..., None, None], A, np.eye(3)))[..., 0] > 1e-6)
    points = np.full(A.shape[:-1], np.nan)
    points[well_posed] = np.linalg.solve(A[well_posed], b[well_posed][..., None])[..., 0]

    offset = points[None] - o
    perpendicular = offset - (offset * d).sum(-1, keepdims=True) * d
    dist2 = (perpendicular**2).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        rms = np.sqrt((w * dist2).sum(axis=0) / w.sum(axis=0))
    rms[~well_posed] = np.nan
    return points, rms


def position_sd(origins: np.ndarray, points: np.ndarray, pixel_sd: np.ndarray, focal_px: np.ndarray) -> np.ndarray:
    """Expected standard deviation of triangulated points from pixel noise alone.

    Each view pins a point down across its line of sight to about
    ``range * pixel_sd / focal`` and not at all along it. Combining the views gives a
    3x3 covariance; the square root of its mean eigenvalue is returned (meters).
    Two cameras looking from nearly the same direction leave the depth along that
    direction poorly determined, and this number grows accordingly.

    ``origins`` is (views, 3); ``points`` is (..., 3); ``pixel_sd`` and ``focal_px``
    are per view, shape (views,) or (views, ...).
    """
    origins = np.asarray(origins, dtype=float)
    points = np.asarray(points, dtype=float)
    info = np.zeros(points.shape[:-1] + (3, 3))
    for v in range(origins.shape[0]):
        ray = points - origins[v]
        rng = np.linalg.norm(ray, axis=-1, keepdims=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            d = ray / rng
        lateral_sd = rng[..., 0] * np.asarray(pixel_sd)[v] / np.asarray(focal_px)[v]
        P = np.eye(3) - d[..., :, None] * d[..., None, :]
        with np.errstate(invalid="ignore", divide="ignore"):
            contribution = P / (lateral_sd**2)[..., None, None]
        info += np.nan_to_num(contribution)
    out = np.full(points.shape[:-1], np.nan)
    ok = np.isfinite(points).all(-1) & (np.linalg.eigvalsh(info)[..., 0] > 1e-9)
    out[ok] = np.sqrt(np.trace(np.linalg.inv(info[ok]), axis1=-2, axis2=-1) / 3.0)
    return out
