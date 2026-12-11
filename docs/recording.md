# Record a session

The app analyzes recordings but does not make them. They are made with the
recorder in [recorder/](../recorder/README.md), a separate program that saves each
camera's pictures in the folder layout below, or with any other program that saves
that layout. (Intel's RealSense Viewer saves `.bag` files, which this software does
not read.)

## Steps

1. **Set up the cameras** as in [Set up the cameras and the table](camera-setup.md).
2. **Make one recording per test.** Start recording a couple of seconds before the
   test and stop a couple of seconds after it. The cameras adjust their exposure in
   the first half second, and the software uses the views of the untouched
   apparatus before and after the test.
3. **A demonstration or a practice run may be in the same recording.** The app lists
   every attempt it finds and scores the last one (for the Nine-Hole Peg Test, the
   last completed one). You can choose another one afterward.
4. **Say "go" as usual.** The spoken start is not in the recording, so the software
   takes the start from the hand: for the Box and Blocks Test, the first reach for
   the blocks. For the Box and Blocks Test and the Functional Dexterity Test this
   makes the score an estimate. You can move the start in the app.
5. **Optional:** lay the [printed marker board](camera-setup.md#optional-the-printed-marker-board)
   on the table for about three seconds before the test.
6. **Put the recording in the patient's folder** as shown below.

## Where the files go

All recordings live under one **data folder**, with one folder per patient. Inside
a patient's folder, one folder per test; inside that, one folder per recording; and
inside that, one folder per camera, named by the camera's serial number.

```
Recordings/                              the data folder
└── P012/                                the patient's name or number
    ├── 9HPT/                            the test
    │   └── recording_20261124_123457/   one recording
    │       ├── 900000000002/            one folder per camera
    │       │   ├── calibration.json
    │       │   ├── timestamps.csv
    │       │   ├── color_000000.jpg ...
    │       │   └── depth_000000.png ...
    │       └── 900000000001/
    ├── BBT/
    └── FDT/
```

- **The test folder** may be called anything that names the test: "9HPT", "Nine Hole
  Peg", "BBT", "Box and Blocks", "FDT", "Functional Dexterity", and so on. The name
  is only a hint. The software also recognizes the apparatus in the video and
  tells you when the two disagree. You can set the test yourself.
- **A recording folder** may also sit directly in the patient's folder, or one or
  two levels deeper (in a folder per visit, for example).
- **Order:** a patient's recordings are listed in the order they were made, read
  from the time stamps inside them, whatever the folders are called.
- **The app never writes into the data folder.** Its results go to a separate
  results folder that you choose in Settings.

What each file must contain is described in [Recording format](recording-setup.md),
for whoever sets up the recording program.

## Disk space

The demonstration recordings take about 5 GB per minute of recording, for both
cameras together. The results take about 0.5 MB per second of recording, or 30 MB
per minute, and include preview videos of each camera.

Both folders hold patient recordings or what is derived from them. Keep them on
this computer or on a drive the clinic protects in the same way.

Next: [Analyze your first recordings](first-analysis.md).
