"""Optional camera-to-camera calibration from a printed marker board.

The cameras are normally related to each other from the moving hand (see
``calibrate``). That needs no preparation, but its result is only as good as the hand
detections it rests on. Where more certainty is wanted, a printed board of square
markers can be laid flat on the table, in view of both cameras, for a few seconds at
any point of a recording. Each camera then works out its position relative to the
board from the markers' known size, and the two answers give the cameras' relation
directly.

The board is a grid of 3 x 4 ArUco markers (dictionary 4x4_50, ids 0 to 11), each
55 mm wide with 7.5 mm between them: 180 x 242.5 mm, which fits both A4 and US
Letter paper. Large markers in a small grid were chosen over a finer chessboard
pattern because the cameras look at the table at a shallow angle from up to a meter
away, where small squares are no longer resolved.

``python -m ue_assess marker-board <file.svg>`` writes the board for printing.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ue_assess.geometry.camera import Intrinsics, Rigid
from ue_assess.io.recording import Camera, RecordingError

COLUMNS, ROWS = 3, 4
MARKER_M = 0.055
GAP_M = 0.0075
_DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

# A sighting is used when at least this many of the twelve markers were found...
MIN_MARKERS = 4
# ...their corners fit the board to within this many pixels (root mean square)...
MAX_FIT_PX = 1.0
# ...and the mirror-image pose that a flat target always allows fits clearly worse.
MIN_AMBIGUITY_RATIO = 2.0
# How many times both cameras must have seen the board at the same moment.
MIN_PAIRS = 5
# Sightings whose camera relation lies further than this from the median of all
# sightings are left out: a board being carried into place gives a few. It is a
# little more than the 8 mm spread that FAIR allows, so it removes only sightings
# that could not belong to a usable relation. Sightings of a board lying still
# agreed to within 0.3 mm on simulated recordings.
SIGHTINGS_AGREE_M = 0.01

# Grade of a relation found from the board. fit_px is the median corner fit of the
# sightings used: FAIR takes any sighting good enough to be used at all (MAX_FIT_PX),
# GOOD asks for half that. The spread is how far the furthest sighting lies from
# the relation: a sighting that far off would move a point at the working distance
# (about 0.8 m, where a pixel is about 1.3 mm) by the reprojection error the hand
# calibration allows for the same grade, 3 px for good and 6 px for fair (4 mm or
# 0.3 degrees, and 8 mm or 0.6 degrees). Simulated recordings fit to 0.15 px and
# spread by less than 0.3 mm and 0.03 degrees.
GOOD = {"fit_px": 0.5, "spread_deg": 0.3, "spread_mm": 4.0}
FAIR = {"fit_px": 1.0, "spread_deg": 0.6, "spread_mm": 8.0}


def board_grade(fit_px: float, spread_mm: float, spread_deg: float) -> str:
    """'good', 'fair' or 'poor' for a relation found from the board."""
    return next((name for name, limit in (("good", GOOD), ("fair", FAIR))
                 if fit_px <= limit["fit_px"] and spread_mm <= limit["spread_mm"] and spread_deg <= limit["spread_deg"]), "poor")


def _board(scale: float) -> cv2.aruco.GridBoard:
    return cv2.aruco.GridBoard((COLUMNS, ROWS), MARKER_M * scale, GAP_M * scale, _DICTIONARY)


@dataclass
class BoardSighting:
    camera_from_board: Rigid
    markers: int
    fit_px: float


def find_board(image_bgr: np.ndarray, intrinsics: Intrinsics, scale: float = 1.0) -> BoardSighting | None:
    """Locate the board in one image and return where the camera is relative to it.

    ``scale`` corrects for a printer that did not print at exactly 100 percent: it
    is the measured length of the board's 100 mm check line divided by 100.
    """
    parameters = cv2.aruco.DetectorParameters()
    # Corners refined by fitting lines to the marker's edges. On simulated views of
    # this board from a meter away it placed the camera to within 0.2 mm, where
    # the detector's default sub-pixel refinement was 2 to 7 mm off.
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    corners, ids, _ = cv2.aruco.ArucoDetector(_DICTIONARY, parameters).detectMarkers(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY))
    if ids is None or len(ids) < MIN_MARKERS:
        return None
    object_points, image_points = _board(scale).matchImagePoints(corners, ids)
    if object_points is None or len(object_points) < 4 * MIN_MARKERS:
        return None
    image_points = image_points.reshape(-1, 2).astype(float)
    # Working with viewing rays instead of pixels applies the camera's own lens
    # model, whichever it is; the pose solver then sees an ideal camera.
    object_points = np.ascontiguousarray(object_points.reshape(-1, 3), dtype=np.float64)
    rays = np.ascontiguousarray(intrinsics.rays(image_points)[:, :2], dtype=np.float64)
    found, rotations, translations, _ = cv2.solvePnPGeneric(object_points, rays, np.eye(3), None, flags=cv2.SOLVEPNP_IPPE)
    if not found:
        return None
    fits = []
    for rvec, tvec in zip(rotations, translations):
        pose = Rigid(cv2.Rodrigues(rvec)[0], tvec.ravel())
        projected = intrinsics.project(pose.apply(object_points))
        fits.append((float(np.sqrt(np.mean(np.sum((projected - image_points) ** 2, axis=1)))), pose))
    fits.sort(key=lambda fit: fit[0])
    best_fit, pose = fits[0]
    ambiguous = len(fits) > 1 and fits[1][0] < MIN_AMBIGUITY_RATIO * best_fit
    if best_fit > MAX_FIT_PX or ambiguous:
        return None
    # Four corners per marker of the board; other markers in view are not counted.
    return BoardSighting(pose, markers=len(object_points) // 4, fit_px=best_fit)


def _mean_rotation(rotations: np.ndarray) -> np.ndarray:
    """The rotation closest to a set of similar rotations (N, 3, 3)."""
    u, _, vt = np.linalg.svd(rotations.mean(axis=0))
    return u @ np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))]) @ vt


def relate_cameras_by_board(cam_a: Camera, cam_b: Camera, time_offset_b: float = 0.0, scale: float = 1.0,
                            every_s: float = 0.25) -> tuple[Rigid, dict] | None:
    """Camera B relative to camera A, from moments at which both saw the board.

    Looks at one frame every ``every_s`` seconds; a moment at which either camera's
    image cannot be read is left out. Returns ``(b_from_a, report)`` or None when the
    board was not seen by both cameras often enough, or the sightings do not agree
    with each other (the board was moving, or was misread).
    """
    start = max(cam_a.color_time[0], cam_b.color_time[0] + time_offset_b)
    stop = min(cam_a.color_time[-1], cam_b.color_time[-1] + time_offset_b)
    relations, fits, markers = [], [], []
    for t in np.arange(start, stop, every_s):
        ia = int(np.argmin(np.abs(cam_a.color_time - t)))
        ib = int(np.argmin(np.abs(cam_b.color_time + time_offset_b - t)))
        try:
            seen_a = find_board(cam_a.read_color(ia), cam_a.calibration.color, scale)
            if seen_a is None:
                continue
            seen_b = find_board(cam_b.read_color(ib), cam_b.calibration.color, scale)
        except RecordingError:
            continue
        if seen_b is None:
            continue
        relations.append(seen_b.camera_from_board.compose(seen_a.camera_from_board.inverse()))
        fits.append(max(seen_a.fit_px, seen_b.fit_px))
        markers.append(min(seen_a.markers, seen_b.markers))
    if len(relations) < MIN_PAIRS:
        return None

    translations = np.array([r.t for r in relations])
    middle = np.median(translations, axis=0)
    agree = np.linalg.norm(translations - middle, axis=1) < SIGHTINGS_AGREE_M
    if agree.sum() < MIN_PAIRS:
        return None
    relation = Rigid(_mean_rotation(np.array([r.R for r, ok in zip(relations, agree) if ok])), translations[agree].mean(axis=0))
    spread_mm = float(np.linalg.norm(translations[agree] - relation.t, axis=1).max() * 1000.0)
    spread_deg = float(max(relation.angle_to(r) for r, ok in zip(relations, agree) if ok))
    report = {
        "method": "printed marker board",
        "frames": int(agree.sum()),
        "fit_px": float(np.median(np.array(fits)[agree])),
        "spread_mm": spread_mm,
        "spread_deg": spread_deg,
        "markers_seen": int(np.median(np.array(markers)[agree])),
        "baseline_m": float(np.linalg.norm(relation.t)),
        "angle_between_cameras_deg": float(np.degrees(np.arccos(np.clip(relation.R[2, 2], -1.0, 1.0)))),
    }
    report["grade"] = board_grade(report["fit_px"], spread_mm, spread_deg)
    return relation, report


# White around the markers on the page. The detector needs a light border around
# every marker; the rest of the sheet provides more. Kept small so that the whole
# drawing fits the printable area of US Letter paper at true size.
PAGE_MARGIN_MM = 5.0
CAPTION_MM = 10.0  # strip below the markers for the check line


def _squares_mm() -> list[tuple[float, float, float, bool]]:
    """Every square to draw, as (left, top, side, white?) in millimeters on the page.

    The board's own coordinates start at the top-left corner of marker 0 and run
    right and down the page, markers numbered row by row, which is how OpenCV lays
    out a GridBoard. A black square is drawn for each marker and its white bits on
    top; a marker is 4 x 4 bits inside a one-bit black frame.
    """
    cell = MARKER_M * 1000.0 / 6.0
    pitch = (MARKER_M + GAP_M) * 1000.0
    squares = []
    for index in range(COLUMNS * ROWS):
        left = PAGE_MARGIN_MM + (index % COLUMNS) * pitch
        top = PAGE_MARGIN_MM + (index // COLUMNS) * pitch
        squares.append((left, top, MARKER_M * 1000.0, False))
        bits = cv2.aruco.generateImageMarker(_DICTIONARY, index, 6, borderBits=1)
        squares.extend((left + c * cell, top + r * cell, cell, True) for r in range(6) for c in range(6) if bits[r, c])
    return squares


def board_size_mm() -> tuple[float, float]:
    """Width and height of the page area the markers and their white margin take up."""
    width = COLUMNS * MARKER_M * 1000.0 + (COLUMNS - 1) * GAP_M * 1000.0 + 2 * PAGE_MARGIN_MM
    height = ROWS * MARKER_M * 1000.0 + (ROWS - 1) * GAP_M * 1000.0 + 2 * PAGE_MARGIN_MM
    return width, height


def board_svg() -> str:
    """The board as an SVG drawing at true size, with a 100 mm line to check the print."""
    width, height = board_size_mm()
    height += CAPTION_MM
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width:g}mm" height="{height:g}mm" viewBox="0 0 {width:g} {height:g}">',
        f'<rect width="{width:g}" height="{height:g}" fill="white"/>',
    ]
    for left, top, side, white in _squares_mm():
        parts.append(f'<rect x="{left:.4f}" y="{top:.4f}" width="{side:.4f}" height="{side:.4f}" fill="{"white" if white else "black"}"/>')
    line_y = height - CAPTION_MM / 2.0
    parts.append(f'<line x1="{PAGE_MARGIN_MM:g}" y1="{line_y:g}" x2="{PAGE_MARGIN_MM + 100:g}" y2="{line_y:g}" stroke="black" stroke-width="0.3"/>')
    for x in (PAGE_MARGIN_MM, PAGE_MARGIN_MM + 100.0):
        parts.append(f'<line x1="{x:g}" y1="{line_y - 2:g}" x2="{x:g}" y2="{line_y + 2:g}" stroke="black" stroke-width="0.3"/>')
    parts.append(f'<text x="{PAGE_MARGIN_MM + 104:g}" y="{line_y + 1.2:g}" font-family="sans-serif" font-size="3.2">'
                 'This line must measure 100 mm. Print at 100% ("actual size").</text>')
    parts.append("</svg>")
    return "\n".join(parts)
