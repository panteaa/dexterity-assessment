# Recorder

Recording is separate from the analysis app. `record.py` records one test from the
two RealSense cameras into the folder layout the analysis reads
([docs/recording-setup.md](../docs/recording-setup.md#folder-layout)): one folder per
patient, one per test, one per recording, and inside it one folder per camera,
named by its serial number, holding `calibration.json`, `timestamps.csv`, the color
images (`color_000000.jpg`, ...) and the depth images (`depth_000000.png`, ...).

It was tested on Windows 11 with a D435 and a D435i (firmware 5.17.0.10) and the
RealSense SDK 2.59.2, each camera on its own USB 3 port.

## Install

The recorder has its own Python environment, apart from the analysis: it needs only
the RealSense SDK, NumPy and OpenCV, and the SDK's Python module is built for one
Python version (3.11 for SDK 2.59).

1. Install the **RealSense SDK 2.0** from
   [its releases](https://github.com/realsenseai/librealsense/releases)
   (`RealSense.SDK-WIN10-<version>.exe`). Open **RealSense Viewer**, check that both
   cameras appear, and update their firmware if it offers to, so that both run the
   same version.
2. From the top of the clone:

       py -3.11 -m venv recorder\.venv
       recorder\.venv\Scripts\activate
       pip install -r recorder\requirements.txt

`record.py` finds the SDK's Python module by itself: it tries the folder that the
environment variable `REALSENSE_SDK_DIR` names, then a `pyrealsense2` installed with
pip, then the SDK's usual install folders (`bin\x64`). On a computer where Windows
application control blocks pip's unsigned copy, the copy that comes with the SDK
installer may still load. Where neither loads, the program says what each attempt
reported.

## Record

    python recorder\record.py --data-folder D:\Recordings --patient P012 --test 9HPT

starts both cameras and records into
`D:\Recordings\P012\9HPT\recording_YYYYMMDD_HHMMSS\`. Press Ctrl+C to stop; the
program then writes the images still waiting and prints how many frames each
camera recorded and lost. Start a couple of seconds before the test and stop a
couple of seconds after it ([Record a session](../docs/recording.md)).

| option | |
|---|---|
| `--fps 60` | frames per second: 60 (default), 30 or 90 |
| `--duration 20` | stop after 20 seconds instead of at Ctrl+C |
| `--out FOLDER` | record into this folder instead, for trying the cameras |
| `--align` | align each depth image to its color image while recording; the analysis does not need it, and at 60 fps it loses about one frame in eight |
| `--hw-sync` | the cameras are joined by a sync cable (below) |

A minute of recording takes about 5 GB. The data folder holds patient recordings:
keep it on a drive the clinic protects, never inside the clone.

## The two cameras' timing

Both cameras write their time stamps on the recording computer's clock
(`ts_domain` `system_time`), so the analysis places them on one timeline. Without a
sync cable each camera still takes its pictures on its own schedule: a frame of one
is up to half a frame period from the nearest frame of the other (8.3 ms at 60 fps,
16.7 ms at 30), by an amount that differs from one recording to the next and drifts
by about 0.35 ms a minute. To see it for a recording:

    python recorder\check_sync.py D:\Recordings\P012\9HPT\recording_20261124_123457

With a sync cable (pin 5 to pin 5 and pin 9 to pin 9 of the cameras' 9-pin
connectors, JST SH 1.0 mm) and `--hw-sync`, the difference stays well under a
millisecond. RealSense sells no such cable.

## Tests

`tests/test_recorder.py`, in the analysis's test suite, writes a recording with the
recorder's own functions and opens it with the analysis's reader. It needs no
cameras and no SDK.
