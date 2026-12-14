"""How far apart in time the two cameras' frames of a recording are, and what was lost.

    python recorder/check_sync.py D:/Recordings/P012/9HPT/recording_20261124_123457

For each depth frame of the first camera it takes the nearest depth frame of the
second and reports the difference. Without a sync cable that is up to half a frame
period (8.3 ms at 60 fps); with one it stays well under a millisecond. It also
reports frames the cameras' counters show as lost and whether both cameras wrote
their time stamps on this computer's clock, which the analysis needs to place them
on one timeline (docs/recording-setup.md).

Needs only numpy, so it also runs in the analysis environment.
"""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SHARED_CLOCKS = {"system_time", "global_time"}  # as in ue_assess.io.recording


@dataclass
class Stream:
    serial: str
    depth_ms: np.ndarray  # time stamps of the distinct depth frames
    lost: int  # frames the depth counter skipped
    domain: str


def read_camera(folder: Path) -> Stream:
    """The distinct depth frames of one camera folder's timestamps.csv."""
    with open(folder / "timestamps.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r.get("depth_fn") and r.get("depth_ts_ms")]
    if not rows:
        raise SystemExit(f"{folder / 'timestamps.csv'} has no complete rows")
    fn = np.array([int(r["depth_fn"]) for r in rows])
    ms = np.array([float(r["depth_ts_ms"]) for r in rows])
    new = np.ones(len(fn), dtype=bool)
    new[1:] = fn[1:] != fn[:-1]  # a row may repeat the previous depth image
    steps = np.diff(fn[new])
    return Stream(folder.name, ms[new], int((steps[steps > 1] - 1).sum()), rows[0].get("ts_domain", "").strip())


def offsets_ms(a: np.ndarray, b: np.ndarray, period_ms: float) -> np.ndarray:
    """For each time in ``a``, the absolute difference to the nearest time in ``b``, where both cameras were running.

    Pairs more than half a frame period apart are left out: there the other camera
    lost the frame.
    """
    a = a[(a >= b[0] - period_ms / 2) & (a <= b[-1] + period_ms / 2)]
    j = np.clip(np.searchsorted(b, a), 1, len(b) - 1)
    nearest = np.minimum(np.abs(a - b[j - 1]), np.abs(a - b[j]))
    return nearest[nearest <= period_ms / 2]


def report(recording: Path) -> str:
    cameras = sorted(d for d in recording.iterdir() if (d / "timestamps.csv").is_file())
    if len(cameras) != 2:
        raise SystemExit(f"{recording} holds {len(cameras)} camera folders with a timestamps.csv; expected 2")
    a, b = (read_camera(d) for d in cameras)
    period = float(np.median(np.diff(a.depth_ms)))
    lines = [f"{s.serial}: {len(s.depth_ms)} depth frames, {s.lost} lost, clock {s.domain or 'not given'}" for s in (a, b)]
    if a.domain != b.domain or a.domain not in SHARED_CLOCKS:
        lines.append("The cameras' time stamps are not on one shared clock: the analysis will estimate the offset from the video.")
        return "\n".join(lines)
    d = offsets_ms(a.depth_ms, b.depth_ms, period)
    lines.append(f"{1000 / period:.0f} fps; {len(d)} frame pairs; difference between the cameras: "
                 f"median {np.median(d):.2f} ms, largest {d.max():.2f} ms (at most {period / 2:.1f} ms without a sync cable)")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__.split("\n\n")[1])
    print(report(Path(sys.argv[1])))
