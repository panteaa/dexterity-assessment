"""Record one test from the two RealSense cameras, in the layout the analysis reads.

    python recorder/record.py --data-folder D:/Recordings --patient P012 --test 9HPT

writes

    D:/Recordings/P012/9HPT/recording_YYYYMMDD_HHMMSS/<serial>/
        calibration.json, timestamps.csv, depth_scale.txt,
        color_000000.jpg ..., depth_000000.png ...

as described in docs/recording-setup.md. Stop with Ctrl+C, or give --duration.

The two cameras run on their own clocks unless a sync cable joins them (--hw-sync).
Both write their time stamps on this computer's clock (``ts_domain`` system_time or
global_time), so the analysis can place them on one timeline; without the cable two
cameras' frames are up to half a frame period apart (8.3 ms at 60 fps), by an amount
that differs from one recording to the next and drifts slowly. check_sync.py
reports it for a recording.

Only the RealSense SDK needs this program; it does not import ue_assess, and runs
with its own Python (recorder/README.md).
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import queue
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# The columns of timestamps.csv (docs/recording-setup.md). ts_ms is the depth image's
# time stamp, as in the recordings the analysis was developed with.
COLUMNS = ["idx", "ts_ms", "color_ts_ms", "depth_ts_ms", "color_fn", "depth_fn", "ts_domain"]

# Where the RealSense SDK's installer puts its Python module, newest layout first.
# REALSENSE_SDK_DIR, when set, is tried before all of them.
SDK_FOLDERS = [
    Path.home() / "Documents" / "RealSense SDK 2.0" / "bin" / "x64",
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "RealSense SDK 2.0" / "bin" / "x64",
    Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")) / "Intel RealSense SDK 2.0" / "bin" / "x64",
]

# Image writer threads per camera. Three keep up with 848 x 480 at 60 fps from two
# cameras on the computer this was tested on (a convention of this program).
WRITERS_PER_CAMERA = 3


def import_realsense():
    """Import pyrealsense2: from the folder REALSENSE_SDK_DIR names, else as installed, else from the SDK's folders.

    Where Windows application control blocks the unsigned module that pip
    installs, the copy that comes with the RealSense SDK installer can still load.
    """
    configured = os.environ.get("REALSENSE_SDK_DIR")
    folders = ([Path(configured)] if configured else []) + SDK_FOLDERS
    errors = []
    for folder in [None] + folders if not configured else folders + [None]:
        if folder is not None:
            if not folder.is_dir():
                continue
            sys.path.insert(0, str(folder))
            if hasattr(os, "add_dll_directory"):
                os.add_dll_directory(str(folder))  # realsense2.dll sits beside the module
        try:
            importlib.invalidate_caches()
            import pyrealsense2 as rs

            return rs
        except ImportError as exc:
            errors.append(f"{folder or 'installed packages'}: {exc}")
            for name in [m for m in sys.modules if m.split(".")[0] == "pyrealsense2"]:
                del sys.modules[name]
            if folder is not None:
                sys.path.remove(str(folder))
    raise SystemExit(
        "Cannot import pyrealsense2 (the RealSense SDK's Python module).\n  "
        + "\n  ".join(errors)
        + f"\nThis is Python {sys.version_info.major}.{sys.version_info.minor}; the module from the SDK installer"
        " loads only in the Python version it was built for (3.11 for SDK 2.59). See recorder/README.md."
    )


def recording_folder(data_folder: Path, patient: str, test: str, started: datetime) -> Path:
    """<data folder>/<patient>/<test>/recording_YYYYMMDD_HHMMSS, the layout of docs/recording-setup.md."""
    return Path(data_folder) / patient / test / started.strftime("recording_%Y%m%d_%H%M%S")


def intrinsics_dict(i) -> dict:
    """An rs2_intrinsics as calibration.json stores it."""
    return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "ppx": i.ppx, "ppy": i.ppy,
            "model": str(i.model), "coeffs": [float(c) for c in i.coeffs]}


def calibration_dict(serial: str, depth_scale_m: float, aligned: bool, depth_intrinsics: dict, color_intrinsics: dict,
                     rotation_col_major, translation_m) -> dict:
    """The content of calibration.json: the factory calibration the SDK reports for one camera."""
    return {
        "serial": serial,
        "depth_scale_m": float(depth_scale_m),
        "depth_aligned_to_color": bool(aligned),
        # Aligned depth images share the color image's pixels; the depth sensor's own
        # calibration is kept anyway, for reference.
        "depth_intrinsics": depth_intrinsics,
        "color_intrinsics": color_intrinsics,
        "depth_to_color": {"rotation_col_major": [float(r) for r in rotation_col_major],
                           "translation_m": [float(t) for t in translation_m]},
    }


def timestamp_row(idx: int, color_ts_ms: float, depth_ts_ms: float, color_fn: int, depth_fn: int, domain: str) -> list:
    """One row of timestamps.csv, in the order of COLUMNS."""
    return [idx, f"{depth_ts_ms:.3f}", f"{color_ts_ms:.3f}", f"{depth_ts_ms:.3f}", color_fn, depth_fn, domain]


def domain_name(domain) -> str:
    """'system_time' from the SDK's timestamp_domain.system_time."""
    return str(domain).split(".")[-1]


class CameraRecorder:
    """Streams one camera and writes its folder: the table on this thread, the images on writer threads."""

    def __init__(self, rs, device, folder: Path, args, sync_mode: int):
        self.rs, self.serial, self.folder, self.args = rs, device.get_info(rs.camera_info.serial_number), folder, args
        self.frames = self.lost = 0
        self.error: str | None = None
        name, usb = device.get_info(rs.camera_info.name), device.get_info(rs.camera_info.usb_type_descriptor)
        role = ("master" if sync_mode == 1 else "slave") if args.hw_sync else "free-run"
        print(f"{name}  serial {self.serial}  firmware {device.get_info(rs.camera_info.firmware_version)}  USB {usb}  {role}")
        if not usb.startswith("3"):
            print(f"  WARNING: {self.serial} is on a USB 2 port; expect lost frames")

        # Always set: a master or slave mode left over from another program would stall a camera without the cable.
        device.first_depth_sensor().set_option(rs.option.inter_cam_sync_mode, sync_mode if args.hw_sync else 0)
        for sensor in device.query_sensors():
            if sensor.supports(rs.option.global_time_enabled):
                sensor.set_option(rs.option.global_time_enabled, 1)  # time stamps on this computer's clock

        config = rs.config()
        config.enable_device(self.serial)
        config.enable_stream(rs.stream.depth, args.width, args.height, rs.format.z16, args.fps)
        config.enable_stream(rs.stream.color, args.width, args.height, rs.format.bgr8, args.fps)
        self.pipeline = rs.pipeline()
        profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color) if args.align else None
        self._write_calibration(profile)

    def _write_calibration(self, profile) -> None:
        rs = self.rs
        depth, color = profile.get_stream(rs.stream.depth), profile.get_stream(rs.stream.color)
        extrinsics = depth.get_extrinsics_to(color)
        scale = profile.get_device().first_depth_sensor().get_depth_scale()
        self.folder.mkdir(parents=True)
        calibration = calibration_dict(
            self.serial, scale, self.align is not None,
            intrinsics_dict(depth.as_video_stream_profile().get_intrinsics()),
            intrinsics_dict(color.as_video_stream_profile().get_intrinsics()),
            extrinsics.rotation, extrinsics.translation)
        (self.folder / "calibration.json").write_text(json.dumps(calibration, indent=2))
        (self.folder / "depth_scale.txt").write_text(f"{scale}\n")

    def run(self, stop: threading.Event) -> None:
        images: queue.Queue = queue.Queue(maxsize=600)
        writers = [threading.Thread(target=_write_images, args=(images,), daemon=True) for _ in range(WRITERS_PER_CAMERA)]
        for w in writers:
            w.start()
        last_depth_fn = None
        try:
            with open(self.folder / "timestamps.csv", "w", newline="") as f:
                table = csv.writer(f)
                table.writerow(COLUMNS)
                while not stop.is_set():
                    try:
                        frames = self.pipeline.wait_for_frames(2000)
                    except RuntimeError:
                        print(f"[{self.serial}] no frames for 2 s")
                        continue
                    if self.align:
                        frames = self.align.process(frames)
                    color, depth = frames.get_color_frame(), frames.get_depth_frame()
                    if not color or not depth:
                        continue
                    idx = self.frames
                    # copy() hands the frame back to the SDK at once; holding it stalls the stream.
                    images.put((self.folder / f"color_{idx:06d}.jpg", np.asanyarray(color.get_data()).copy()))
                    images.put((self.folder / f"depth_{idx:06d}.png", np.asanyarray(depth.get_data()).copy()))
                    table.writerow(timestamp_row(idx, color.get_timestamp(), depth.get_timestamp(), color.get_frame_number(),
                                                 depth.get_frame_number(), domain_name(depth.get_frame_timestamp_domain())))
                    if last_depth_fn is not None and depth.get_frame_number() > last_depth_fn + 1:
                        self.lost += depth.get_frame_number() - last_depth_fn - 1
                    last_depth_fn = depth.get_frame_number()
                    self.frames += 1
        except Exception as exc:  # reported by main; the other camera stops too
            self.error = f"{type(exc).__name__}: {exc}"
            stop.set()
        finally:
            self.pipeline.stop()
            for _ in writers:
                images.put(None)
            for w in writers:
                w.join()  # every image on disk before the program ends: a cut-off JPEG is refused by the analysis


def _write_images(images: queue.Queue) -> None:
    while (item := images.get()) is not None:
        path, image = item
        if not cv2.imwrite(str(path), image):
            print(f"cannot write {path}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--data-folder", type=Path, help="the data folder that holds one folder per patient")
    p.add_argument("--patient", help="the patient's name or number: the folder in the data folder")
    p.add_argument("--test", help="the test, as its folder is named: 9HPT, BBT, FDT, ...")
    p.add_argument("--out", type=Path, help="write the recording into this folder instead (for trying the cameras)")
    p.add_argument("--fps", type=int, default=60, choices=(30, 60, 90))
    p.add_argument("--width", type=int, default=848)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--align", action="store_true",
                   help="align each depth image to its color image while recording (loses frames at 60 fps; the analysis does not need it)")
    p.add_argument("--hw-sync", action="store_true", help="the cameras are joined by a sync cable: make the first one master")
    p.add_argument("--master", help="serial number of the camera that leads with --hw-sync (default: the lower one)")
    p.add_argument("--duration", type=float, default=0, help="stop after this many seconds (default: at Ctrl+C)")
    args = p.parse_args(argv)
    if not args.out and not (args.data_folder and args.patient and args.test):
        p.error("give --data-folder, --patient and --test, or --out")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    rs = import_realsense()
    devices = {d.get_info(rs.camera_info.serial_number): d for d in rs.context().query_devices()}
    if len(devices) != 2:
        raise SystemExit(f"Expected 2 RealSense cameras, found {len(devices)}: {', '.join(devices) or 'none'}")
    serials = sorted(devices)
    if args.master:
        if args.master not in devices:
            raise SystemExit(f"--master {args.master} is not connected ({', '.join(serials)} are)")
        serials.sort(key=lambda s: s != args.master)

    started = datetime.now()
    folder = args.out or recording_folder(args.data_folder, args.patient, args.test, started)
    if folder.exists() and any(folder.iterdir()):
        raise SystemExit(f"{folder} already holds files; choose another folder")
    cameras = [CameraRecorder(rs, devices[s], folder / s, args, sync_mode) for s, sync_mode in zip(serials, (1, 2))]

    stop = threading.Event()
    threads = [threading.Thread(target=c.run, args=(stop,)) for c in cameras]
    for t in threads:
        t.start()
    print(f"Recording to {folder.resolve()}  ({'Ctrl+C' if not args.duration else f'{args.duration:g} s'} to stop)")
    t0 = time.time()
    try:
        while any(t.is_alive() for t in threads) and not (args.duration and time.time() - t0 >= args.duration):
            time.sleep(0.2)
    except KeyboardInterrupt:
        pass
    stop.set()
    print("Stopping, writing the last images ...")
    for t in threads:
        t.join()

    seconds = time.time() - t0
    for c in cameras:
        print(f"[{c.serial}] {c.frames} frames in {seconds:.1f} s ({c.frames / seconds:.1f} fps), {c.lost} lost"
              + (f", stopped by {c.error}" if c.error else ""))
    print(f"Check the timing with:  python recorder/check_sync.py \"{folder}\"")
    return 1 if any(c.error for c in cameras) else 0


if __name__ == "__main__":
    sys.exit(main())
