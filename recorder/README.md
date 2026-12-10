# Recorder

Recording is separate from the analysis app. This folder is for the scripts that
record a session from the two RealSense cameras; they are added here by the group
that maintains them.

Whatever records a session, the analysis expects the result in the folder layout
described in [docs/recording-setup.md](../docs/recording-setup.md#folder-layout):
one folder per patient, one per test, one per recording, and inside it one folder
per camera, named by its serial number, holding `calibration.json`,
`timestamps.csv`, the color images (`color_000000.jpg`, ...) and the depth images
(`depth_000000.png`, ...).
