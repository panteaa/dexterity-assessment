# Recording format

What a recording program must write for this software to read a recording. For
where to put the cameras, see [Set up the cameras and the table](camera-setup.md);
for making recordings, see [Record a session](recording.md).

## Cameras

Two Intel RealSense depth cameras of the D435 family, recorded with color and
depth at 848 x 480 pixels and 60 frames per second (30 also works: the movement
measures need the hand's position at least 24 times a second). Each camera's folder
must contain its factory calibration (`calibration.json`, below). The files do not
say how the two cameras are placed relative to each other; the software works that
out from each recording
([how-it-works.md](how-it-works.md#3-where-the-table-and-the-cameras-are)).

## Folder layout

The recorder in [recorder/](../recorder/README.md) writes the layout described
below. Recordings may come from any other program that writes it too (Intel's
RealSense Viewer saves `.bag` files, which this software does not read).

One folder per patient, named with the patient's name or number. Inside it, one
folder per test, and inside that one folder per recording:

    <data folder>/
        <patient name or number>/
            9HPT/
                recording_20261124_123457/
                    900000000002/            one folder per camera, named by serial number
                        calibration.json     factory calibration of this camera
                        timestamps.csv       one row per saved frame pair
                        color_000000.jpg ... color image (JPEG, 8 bits per channel)
                        depth_000000.png ... depth image (PNG, one channel of 16 bits)
                    900000000001/
                        ...
            BBT/
                recording_.../
            FDT/
                recording_.../

The test folder may be called anything that names the test ("9HPT", "Nine Hole
Peg", "BBT", "Box and Blocks", "FDT", "Functional Dexterity", ...). The name is only
a hint: the software also recognizes the apparatus in the video, tells you when the
two disagree, and you can set the test by hand. A recording may also sit directly
in the patient folder, or one or two levels deeper.

Recordings are ordered by the time stamp of their first frame, so a patient's
recordings appear in the order they were made whatever the folders are called.
Where the time stamps are not on the recording computer's clock (see `ts_domain`
below), the date and time are read from the folder name instead, written as
`YYYYMMDD_HHMMSS` as in `recording_20261124_123457`.

The software never writes into the data folder. Results go to the results folder
chosen under Settings.

### calibration.json

    {
      "serial": "900000000002",
      "depth_scale_m": 0.001,
      "depth_aligned_to_color": false,
      "depth_intrinsics": {"width": 848, "height": 480, "fx": ..., "fy": ..., "ppx": ..., "ppy": ...,
                           "model": "distortion.brown_conrady", "coeffs": [0, 0, 0, 0, 0]},
      "color_intrinsics": {... same fields ...},
      "depth_to_color": {"rotation_col_major": [9 numbers], "translation_m": [3 numbers]}
    }

These are the values the RealSense SDK reports for the two streams
(`rs2_intrinsics`, `rs2_extrinsics`); the rotation is stored column by column, as
the SDK stores it. `model` is `brown_conrady`, `inverse_brown_conrady`,
`modified_brown_conrady` or `none` (the SDK's `distortion.` prefix may stay on);
coefficients that are all zero mean no distortion. When the recorder has already
aligned each depth image to its color image, `depth_aligned_to_color` is `true` and
`depth_intrinsics` and `depth_to_color` are not needed. `serial` names the camera;
without it, the folder name does.

### timestamps.csv

    idx,ts_ms,color_ts_ms,depth_ts_ms,color_fn,depth_fn,ts_domain
    0,1795541581322.79,1795541581330.95,1795541581322.79,109,107,system_time

A header row names the columns; their order does not matter. A row is written
whenever either stream delivers a new image, so consecutive rows often repeat one of
the two images; the software sorts that out. The columns:

- `idx`: the number in the image file names of that row, written with six digits
  (`color_000109.jpg`, `depth_000109.png`). A row's image files need to exist only
  where the row brings a new image; a missing one is reported in the app.
- `color_ts_ms`, `depth_ts_ms`: the time stamps of the color and of the depth image,
  in milliseconds; a repeated image keeps its time stamp, and each new one has a
  later one. When the clock is shared (below) they are milliseconds since 1 January
  1970 on the recording computer's clock, which gives the recording its date and
  time.
- `ts_ms`: one time stamp for the row, used when either of the two columns above
  is missing. The recorder the software was developed with writes the
  depth image's time stamp here.
- `color_fn`, `depth_fn`: the camera's own frame counters. They distinguish a repeated
  image from a new one and show frames the camera dropped. Without them, an unchanged time
  stamp marks a repeated image.
- `ts_domain`: the clock of the time stamps, read from the first row. It must be
  `system_time` or `global_time`, the same for both cameras, for the two cameras'
  clocks to be comparable; with anything else, or without the column, the software
  estimates the offset between the cameras from the video and reports that it did.

A last row with empty fields, as left by a recorder that stopped mid-write, is
ignored and reported. Depth images hold the distance in units of `depth_scale_m`, with 0 for
no reading.
