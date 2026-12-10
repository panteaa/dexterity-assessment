"""Camera models: intrinsics, rigid transforms and the depth seen at color pixels.

Conventions used everywhere in this package:

* Camera frame: x right, y down, z forward (the usual pinhole convention, same as
  librealsense and OpenCV). Units are meters.
* Pixels: (u, v) with u along image columns and v along rows. Pixel centers sit on
  integer coordinates, so the top-left pixel is (0, 0).
* A ``Rigid`` named ``a_from_b`` maps points expressed in frame b into frame a:
  ``p_a = R @ p_b + t``.

The distortion handling mirrors librealsense's ``rs2_project_point_to_pixel`` and
``rs2_deproject_pixel_to_point`` so that calibration files written by a RealSense
recorder are interpreted the way the SDK itself would interpret them.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Distortion models as named by librealsense. "none" covers the common case where the
# five coefficients are all zero (D400 depth streams and most D435 color streams).
# Coefficient order is librealsense's: [k1, k2, p1, p2, k3].
_MODELS = {"none", "brown_conrady", "inverse_brown_conrady"}


def _normalize_model(name: str | None) -> str:
    """The model's name as used here, from any of the spellings librealsense itself writes.

    pyrealsense2 writes 'distortion.brown_conrady', the C API's enumeration is
    RS2_DISTORTION_BROWN_CONRADY, and rs2_distortion_to_string and
    rs-enumerate-devices write 'Brown Conrady'. A model this module does not
    implement (Kannala-Brandt and f-theta, the fisheye models) raises ValueError:
    reading its coefficients with another model's formula would misplace every
    pixel without a sign that anything is wrong.
    """
    if not name:
        raise ValueError("lens distortion coefficients are given without the name of their model")
    model = name.strip().lower().removeprefix("distortion.").removeprefix("rs2_distortion_").replace(" ", "_").replace("-", "_")
    if model == "modified_brown_conrady":
        # librealsense projects this model with exactly the same formula as the
        # inverse model, so one code path serves both.
        return "inverse_brown_conrady"
    if model not in _MODELS:
        raise ValueError(f"lens distortion model '{name}' is not supported")
    return model


def _distort(x: np.ndarray, y: np.ndarray, k: tuple[float, ...], model: str) -> tuple[np.ndarray, np.ndarray]:
    """Ideal normalized coordinates -> distorted ones (rs2_project_point_to_pixel)."""
    k1, k2, p1, p2, k3 = k
    r2 = x * x + y * y
    f = 1.0 + k1 * r2 + k2 * r2 * r2 + k3 * r2 * r2 * r2
    if model == "inverse_brown_conrady":
        # The SDK scales by the radial factor first and feeds the scaled values into
        # the tangential terms, while r2 stays that of the unscaled point.
        x, y = x * f, y * f
        return x + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x), y + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y)
    return (
        x * f + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x),
        y * f + 2.0 * p2 * x * y + p1 * (r2 + 2.0 * y * y),
    )


def _undistort(x: np.ndarray, y: np.ndarray, k: tuple[float, ...], model: str) -> tuple[np.ndarray, np.ndarray]:
    """Distorted normalized coordinates -> ideal ones (rs2_deproject_pixel_to_point).

    Neither model has a closed-form inverse. The SDK runs ten fixed-point rounds,
    which it found empirically to be enough; we do the same so results match.
    """
    k1, k2, p1, p2, k3 = k
    xo, yo = x, y
    for _ in range(10):
        r2 = x * x + y * y
        icdist = 1.0 / (1.0 + ((k3 * r2 + k2) * r2 + k1) * r2)
        if model == "inverse_brown_conrady":
            xq, yq = x / icdist, y / icdist
        else:
            xq, yq = x, y
        dx = 2.0 * p1 * xq * yq + p2 * (r2 + 2.0 * xq * xq)
        dy = 2.0 * p2 * xq * yq + p1 * (r2 + 2.0 * yq * yq)
        x, y = (xo - dx) * icdist, (yo - dy) * icdist
    return x, y


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics of one image stream."""

    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    model: str = "none"
    coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, d: dict) -> "Intrinsics":
        """Build from the ``*_intrinsics`` block of a recorder ``calibration.json``."""
        coeffs = tuple(float(c) for c in d.get("coeffs", (0, 0, 0, 0, 0)))
        coeffs = (coeffs + (0.0,) * 5)[:5]
        # With all coefficients zero every model is the plain pinhole, whatever its name.
        model = _normalize_model(d.get("model")) if any(coeffs) else "none"
        return cls(
            width=int(d["width"]),
            height=int(d["height"]),
            fx=float(d["fx"]),
            fy=float(d["fy"]),
            cx=float(d.get("ppx", d.get("cx"))),
            cy=float(d.get("ppy", d.get("cy"))),
            model=model,
            coeffs=coeffs,
        )

    def project(self, points: np.ndarray) -> np.ndarray:
        """Project camera-frame points (..., 3) to pixels (..., 2).

        Points at or behind the camera plane come back as NaN rather than as a
        mirrored pixel, so callers cannot mistake them for visible points.
        """
        points = np.asarray(points, dtype=float)
        z = points[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            x = points[..., 0] / z
            y = points[..., 1] / z
        if self.model != "none":
            x, y = _distort(x, y, self.coeffs, self.model)
        uv = np.stack([x * self.fx + self.cx, y * self.fy + self.cy], axis=-1)
        uv[~(z > 0)] = np.nan
        return uv

    def rays(self, pixels: np.ndarray) -> np.ndarray:
        """Return the z=1 ray (x, y, 1) through each pixel (..., 2), undistorted."""
        pixels = np.asarray(pixels, dtype=float)
        x = (pixels[..., 0] - self.cx) / self.fx
        y = (pixels[..., 1] - self.cy) / self.fy
        if self.model != "none":
            x, y = _undistort(x, y, self.coeffs, self.model)
        return np.stack([x, y, np.ones_like(x)], axis=-1)

    def deproject(self, pixels: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
        """Back-project pixels (..., 2) with metric depth (...) to camera points (..., 3)."""
        return self.rays(pixels) * np.asarray(depth_m, dtype=float)[..., None]

    def contains(self, pixels: np.ndarray, margin: float = 0.0) -> np.ndarray:
        """True where a pixel lies inside the image, optionally shrunk by ``margin``."""
        pixels = np.asarray(pixels, dtype=float)
        u, v = pixels[..., 0], pixels[..., 1]
        return (u >= margin) & (u <= self.width - 1 - margin) & (v >= margin) & (v <= self.height - 1 - margin)


@dataclass(frozen=True)
class Rigid:
    """A rigid transform ``p_out = R @ p_in + t``."""

    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    t: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def __post_init__(self) -> None:
        object.__setattr__(self, "R", np.asarray(self.R, dtype=float).reshape(3, 3))
        object.__setattr__(self, "t", np.asarray(self.t, dtype=float).reshape(3))

    @classmethod
    def from_realsense(cls, d: dict) -> "Rigid":
        """Build from an ``rs2_extrinsics``-style block.

        librealsense stores the rotation column-major: element ``i`` of the flat list
        is ``R[i % 3, i // 3]``. A list under ``rotation_col_major`` is read that
        way. A list under ``rotation`` is read row by row. The translation, in
        meters, is taken from ``translation_m`` or else ``translation``. The matrix
        is replaced by the nearest true rotation.
        """
        if "rotation_col_major" in d:
            R = np.asarray(d["rotation_col_major"], dtype=float).reshape(3, 3).T
        else:
            R = np.asarray(d["rotation"], dtype=float).reshape(3, 3)
        t = np.asarray(d.get("translation_m", d.get("translation")), dtype=float)
        return cls(_nearest_rotation(R), t)

    def apply(self, points: np.ndarray) -> np.ndarray:
        """Transform points (..., 3)."""
        return np.asarray(points, dtype=float) @ self.R.T + self.t

    def rotate(self, vectors: np.ndarray) -> np.ndarray:
        """Rotate direction vectors (..., 3) without translating them."""
        return np.asarray(vectors, dtype=float) @ self.R.T

    def inverse(self) -> "Rigid":
        return Rigid(self.R.T, -self.R.T @ self.t)

    def compose(self, other: "Rigid") -> "Rigid":
        """Return the transform that applies ``other`` first, then ``self``."""
        return Rigid(self.R @ other.R, self.R @ other.t + self.t)

    def angle_to(self, other: "Rigid") -> float:
        """Rotation angle in degrees between the two transforms' orientations."""
        cos = (np.trace(self.R.T @ other.R) - 1.0) / 2.0
        return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))

    def to_dict(self) -> dict:
        return {"R": self.R.tolist(), "t": self.t.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Rigid":
        return cls(np.asarray(d["R"]), np.asarray(d["t"]))


def _nearest_rotation(R: np.ndarray) -> np.ndarray:
    """Project a nearly orthonormal matrix onto the closest proper rotation.

    Calibration files are written with limited precision, so the stored matrix can be
    off from orthonormal by a few 1e-7. Left alone, that error would scale distances.
    """
    U, _, Vt = np.linalg.svd(R)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    return U @ D @ Vt


@dataclass(frozen=True)
class CameraCalibration:
    """Everything the factory calibration tells us about one RGB-D camera."""

    serial: str
    color: Intrinsics
    depth: Intrinsics
    color_from_depth: Rigid
    depth_scale_m: float
    depth_aligned_to_color: bool = False

    @classmethod
    def from_dict(cls, d: dict) -> "CameraCalibration":
        aligned = bool(d.get("depth_aligned_to_color", False))
        color = Intrinsics.from_dict(d["color_intrinsics"])
        # When the recorder already aligned depth to color, the depth image shares the
        # color camera's geometry and there is no transform left to apply.
        depth = color if aligned else Intrinsics.from_dict(d["depth_intrinsics"])
        extr = Rigid() if aligned else Rigid.from_realsense(d["depth_to_color"])
        return cls(
            serial=str(d.get("serial", "")),
            color=color,
            depth=depth,
            color_from_depth=extr,
            depth_scale_m=float(d["depth_scale_m"]),
            depth_aligned_to_color=aligned,
        )

    def depth_points(self, depth_raw: np.ndarray, max_range_m: float = 4.0) -> tuple[np.ndarray, np.ndarray]:
        """Turn a raw depth image into a point cloud in the *color* camera frame.

        Returns ``(points, pixels)`` where ``points`` is (N, 3) in meters and
        ``pixels`` is (N, 2) holding the (u, v) of each point in the depth image.
        Zero depth (no measurement) and anything beyond ``max_range_m`` are dropped;
        stereo depth from a D400 camera is not usable that far out for this purpose.
        """
        z = depth_raw.astype(np.float32) * self.depth_scale_m
        v, u = np.nonzero((z > 0) & (z < max_range_m))
        pixels = np.stack([u, v], axis=1)
        points = self.depth.deproject(pixels, z[v, u])
        return self.color_from_depth.apply(points), pixels

    def depth_at_color_pixels(
        self,
        depth_raw: np.ndarray,
        pixels: np.ndarray,
        *,
        near_m: float = 0.25,
        far_m: float = 2.5,
        steps: int = 48,
    ) -> np.ndarray:
        """Depth (meters, color camera frame) seen at given color pixels.

        ``pixels`` is (..., 2). Returns an array of the leading shape with NaN where
        the depth image has no measurement for that pixel.

        The depth pixel that corresponds to a color pixel depends on how far away
        the surface is, which is the unknown. As librealsense does, we walk the short
        segment of the depth image on which the answer must lie (the projection of
        the color pixel's ray between ``near_m`` and ``far_m``) and keep the samples
        whose own depth reading puts them back on that ray. Where two surfaces
        qualify, the nearer one is what the color camera actually sees.

        This is much cheaper than registering the whole depth image when only a few
        dozen pixels are needed, as for hand keypoints.
        """
        pixels = np.asarray(pixels, dtype=float)
        lead = pixels.shape[:-1]
        flat = pixels.reshape(-1, 2)
        scale = self.depth_scale_m
        if self.depth_aligned_to_color:
            u = np.round(flat[:, 0]).astype(int)
            v = np.round(flat[:, 1]).astype(int)
            inside = (u >= 0) & (u < depth_raw.shape[1]) & (v >= 0) & (v < depth_raw.shape[0]) & np.isfinite(flat).all(1)
            out = np.full(len(flat), np.nan)
            out[inside] = depth_raw[v[inside], u[inside]] * scale
            out[out <= 0] = np.nan
            return out.reshape(lead)

        rays = self.color.rays(flat)  # (K, 3)
        # Even steps in inverse depth are even steps along the segment in the image.
        z_try = 1.0 / np.linspace(1.0 / near_m, 1.0 / far_m, steps)  # (S,)
        points_color = rays[:, None, :] * z_try[None, :, None]  # (K, S, 3)
        depth_from_color = self.color_from_depth.inverse()
        points_depth = depth_from_color.apply(points_color)
        uv = self.depth.project(points_depth)
        h, w = depth_raw.shape
        with np.errstate(invalid="ignore"):
            ui = np.round(uv[..., 0])
            vi = np.round(uv[..., 1])
        inside = (ui >= 0) & (ui < w) & (vi >= 0) & (vi < h)
        ui = np.where(inside, ui, 0).astype(int)
        vi = np.where(inside, vi, 0).astype(int)
        measured = depth_raw[vi, ui].astype(float) * scale  # z in the depth frame
        measured[~inside | (measured <= 0)] = np.nan
        # A sample fits when the surface measured there lies at the depth we assumed
        # for it. The allowance covers the spacing of the hypotheses at that range
        # plus depth noise, so a real surface is never stepped over.
        spacing = np.abs(np.gradient(z_try))[None, :]
        with np.errstate(invalid="ignore"):
            fits = np.abs(measured - points_depth[..., 2]) < (spacing + 0.01)
        first = np.argmax(fits, axis=1)  # hypotheses run from near to far
        found = fits[np.arange(len(flat)), first]
        z_depth_frame = measured[np.arange(len(flat)), first]
        # Express the measured point in the color frame to report its z there.
        pix = np.stack([ui[np.arange(len(flat)), first], vi[np.arange(len(flat)), first]], axis=1)
        with np.errstate(invalid="ignore"):
            z_color = self.color_from_depth.apply(self.depth.deproject(pix, z_depth_frame))[:, 2]
        z_color[~found] = np.nan
        return z_color.reshape(lead)
