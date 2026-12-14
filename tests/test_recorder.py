"""The recorder (recorder/record.py) writes what the analysis reads; check_sync.py measures the cameras' offset.

The recorder runs in its own environment and needs the RealSense SDK only to
record, so these tests load its files directly and use its writing functions
without cameras.
"""

import csv
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pytest

from ue_assess.io.recording import open_recording

RECORDER = Path(__file__).resolve().parents[1] / "recorder"


def _load(name):
    spec = importlib.util.spec_from_file_location(f"recorder_{name}", RECORDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look their module up while it runs
    spec.loader.exec_module(module)
    return module


record = _load("record")
check_sync = _load("check_sync")

# The intrinsics a D435 reported at 848 x 480.
DEPTH = {"width": 848, "height": 480, "fx": 427.76, "fy": 427.76, "ppx": 426.80, "ppy": 238.53,
         "model": "distortion.brown_conrady", "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]}
COLOR = {"width": 848, "height": 480, "fx": 610.2, "fy": 609.9, "ppx": 421.3, "ppy": 244.1,
         "model": "distortion.inverse_brown_conrady", "coeffs": [0.0, 0.0, 0.0, 0.0, 0.0]}


def _write_camera(folder: Path, serial: str, start_ms: float, frames: int, period_ms: float, lost: set[int] = frozenset()):
    """A camera folder as record.py writes it, with small images."""
    folder.mkdir(parents=True)
    calibration = record.calibration_dict(serial, 0.001, False, DEPTH, COLOR, [1, 0, 0, 0, 1, 0, 0, 0, 1], [0.015, 0, 0])
    (folder / "calibration.json").write_text(json.dumps(calibration))
    with open(folder / "timestamps.csv", "w", newline="") as f:
        table = csv.writer(f)
        table.writerow(record.COLUMNS)
        idx = 0
        for n in range(frames):
            if n in lost:
                continue
            t = start_ms + n * period_ms
            table.writerow(record.timestamp_row(idx, t + 0.4, t, 100 + n, 200 + n, "system_time"))
            cv2.imwrite(str(folder / f"color_{idx:06d}.jpg"), np.full((6, 8, 3), 128, np.uint8))
            cv2.imwrite(str(folder / f"depth_{idx:06d}.png"), np.full((6, 8), 900, np.uint16))
            idx += 1


def test_the_recording_folder_follows_the_documented_layout(tmp_path):
    folder = record.recording_folder(tmp_path, "P012", "9HPT", datetime(2026, 11, 24, 12, 34, 57))
    assert folder == tmp_path / "P012" / "9HPT" / "recording_20261124_123457"


def test_the_columns_are_those_of_the_documented_table():
    assert record.COLUMNS == ["idx", "ts_ms", "color_ts_ms", "depth_ts_ms", "color_fn", "depth_fn", "ts_domain"]
    # ts_ms carries the depth image's time stamp.
    assert record.timestamp_row(3, 1000.5, 1000.0, 7, 8, "system_time") == [3, "1000.000", "1000.500", "1000.000", 7, 8, "system_time"]


def test_the_analysis_opens_what_the_recorder_writes(tmp_path):
    rec = tmp_path / "recording_20261124_123457"
    _write_camera(rec / "900000000001", "900000000001", 1_795_540_405_443.7, 30, 1000 / 60)
    _write_camera(rec / "900000000002", "900000000002", 1_795_540_405_447.9, 28, 1000 / 60, lost={10})

    recording = open_recording(rec)

    assert set(recording.cameras) == {"900000000001", "900000000002"}
    assert recording.clock_shared and not recording.issues
    first, second = recording.cameras["900000000001"], recording.cameras["900000000002"]
    assert first.n_color == first.n_depth == 30
    assert first.fps == pytest.approx(60, rel=1e-3)
    assert first.calibration.depth_scale_m == 0.001
    # The frame lost by the second camera is found from its counters.
    assert [(g.kind, g.lost) for g in second.gaps] == [("color", 1), ("depth", 1)]
    # The second camera started 4.2 ms after the first, on the shared clock.
    assert second.depth_time[0] - first.depth_time[0] == pytest.approx(0.0042, abs=1e-6)


def test_check_sync_reports_the_offset_between_the_cameras(tmp_path):
    rec = tmp_path / "recording_20261124_123457"
    _write_camera(rec / "900000000001", "900000000001", 1_795_540_405_443.7, 120, 1000 / 60)
    _write_camera(rec / "900000000002", "900000000002", 1_795_540_405_447.9, 120, 1000 / 60, lost={50, 51})

    cameras = [check_sync.read_camera(rec / s) for s in ("900000000001", "900000000002")]
    assert [c.lost for c in cameras] == [0, 2]
    offsets = check_sync.offsets_ms(cameras[0].depth_ms, cameras[1].depth_ms, 1000 / 60)
    # Epoch milliseconds near 1.8e12 carry about 0.0002 ms of float rounding.
    assert np.median(offsets) == pytest.approx(4.2, abs=1e-3)
    assert "median 4.20 ms" in check_sync.report(rec)


def test_check_sync_says_when_the_clocks_are_not_shared(tmp_path):
    rec = tmp_path / "recording_20261124_123457"
    for serial in ("900000000001", "900000000002"):
        _write_camera(rec / serial, serial, 0.0, 10, 1000 / 60)
        table = rec / serial / "timestamps.csv"
        table.write_text(table.read_text().replace("system_time", "hardware_clock"))
    assert "not on one shared clock" in check_sync.report(rec)
