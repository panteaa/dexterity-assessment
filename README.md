# Dexterity assessment

Hand dexterity tests such as the **Nine-Hole Peg Test**, the **Box and Blocks Test**
and the **Functional Dexterity Test** are scored by hand: the clinician runs a
stopwatch or counts blocks while watching the patient. The result is a single time
or count. It says nothing about how the hand moved, and the score cannot be checked
afterward because nothing of the test is kept.

This app records each test with two Intel RealSense depth cameras, placed wherever
both see the hand and the apparatus, and scores it from the video. The software
works out where the cameras are, finds the apparatus and the hand, times or counts
the test, and describes how the hand moved. Every result shows how far it can be
trusted, and the clinician can correct anything the software got wrong.

The goal is a record of each test that a clinician can check against the video and
compare across visits: the usual score, plus how the hand moved to reach it.
Everything runs on the clinic's own computer, so patient recordings never leave it.

For the details, see the paper: arXiv link to be added.

![A recording in the app: the two camera views with the tracked hand, the score with its status, the 3D view, the timeline strip and the tabs](docs/images/app-recording.png)

> **Research software, not a medical device.** See [How far it has been
> checked](#how-far-it-has-been-checked). A clinician must check every result
> against the recording, and the app is built to make that easy.

## Download

[![Download for Mac](docs/images/download-mac.svg)](https://github.com/panteaa/dexterity-assessment/releases/latest/download/Dexterity-Assessment-Mac.dmg)

Mac with Apple silicon and macOS 15 or later. No terminal is needed. The app is not
signed yet, so the first time you open it the computer asks whether to trust it: see
[Install and start the app](docs/install.md).

No Windows installer yet. On Windows the app can be installed from source (see [For
developers](#for-developers)), though it hasn't been tested there.

A three-minute [tutorial video](tutorial-video/tutorial.mp4) (no sound) walks through
the app with one recording.

## Quick start

[A short demonstration](docs/images/demo.gif): open a patient, open a recording,
play it with the hand drawn on the videos, pick a curve on the timeline, look at the
range of motion, write the report.

1. **Set up the cameras** so that both see the hand and the apparatus from different
   directions ([camera setup](docs/camera-setup.md)) and record each test
   ([recording](docs/recording.md)).
2. **Open the app**, fetch the hand model files once on its set-up page
   ([install](docs/install.md)), choose the folder with the recordings in
   **Settings**, pick a patient and press **Analyze**
   ([first analysis](docs/first-analysis.md)).
3. **Open a recording** to check the score against the video, correct what is wrong,
   compare visits and write the report ([reading a result](docs/reading-results.md)).

## Documentation

Start with the [documentation index](docs/Home.md), or go straight to a page:

- Using the app: [install](docs/install.md), [camera setup](docs/camera-setup.md),
  [recording](docs/recording.md), [first analysis](docs/first-analysis.md),
  [reading a result](docs/reading-results.md), [report and chat](docs/assistant.md),
  [troubleshooting](docs/troubleshooting.md)
- How it works: [how each test is read](docs/tests.md),
  [movement measures](docs/measures.md), [the analysis](docs/how-it-works.md),
  [recording format](docs/recording-setup.md)

## What you get

- **The test score**: time to complete (Nine-Hole Peg Test), blocks carried in 60 s
  (Box and Blocks Test), time to turn all pegs, total with penalties and pegs per
  second (Functional Dexterity Test).
- **One screen per recording**: the two videos with the tracked hand, a 3D view,
  the score, and tabs for the timeline, the measures, the range of motion and your
  annotations. Hover over anything on the page for an explanation.
- **Every event on a timeline**: peg in, peg out, block carried over, peg turned,
  with numbered cycles. Any two measured curves (speed, hand opening, a joint
  angle) can be drawn against time.
- **Movement measures** for each movement of the hand, such as movement time, peak
  speed, smoothness and hand opening.
- **Range of motion**: the lowest, highest and typical angle of the finger and thumb
  joints, the turn of the palm, and an estimate of the wrist's angles, as used in
  the test. These are computed from the video and are not goniometer measurements.
- **A status on every number**: measured, estimated, unreliable or not available,
  with the reasons in plain words.
- **Corrections** that replace what the software found: the test, the hand, the
  start and end of the timed trial, and penalties. You can also enter your own
  score next to the software's.
- **Annotations**: marks on moments and spans of a recording, each with a kind and
  a few words, made with the mouse or the keyboard. Each recording also has a note.
- **For each patient**: every recording in time order, the scores by visit, trends
  of the score and of chosen measures, and a side-by-side comparison of visits.
- **A report** in four formats (SOAP, DAP, narrative, bullets), written by the
  software from the results, which you can edit, copy, download or print.
- **A chat** that answers questions about the recordings from their results.
- **An optional language model**, running on this computer, that can word the
  closing part of the report and the chat's answers. What it writes is checked
  against the results, and nothing leaves the computer ([the report and the
  chat](docs/assistant.md)).

## How far it has been checked

No patient recordings have been analyzed yet. The analysis has been checked on one
demonstration session of a healthy adult, recorded with the two-camera layout
described in [camera setup](docs/camera-setup.md). The software was also developed on
that session. The scores were compared with a count and timings read off the video
frame by frame: 47 against 47 blocks, 24.05 s against about 24.0 s, and 23.01 s
against 23.05 s.

The joint angles of the range of motion have not been compared with a goniometer
([details](docs/how-it-works.md#range-of-motion)). Patients, other
clinics and other apparatus have not been tried.
Details: [how these were checked](docs/tests.md#how-these-were-checked).

## For developers

Install from source (Python 3.12):

    git clone https://github.com/panteaa/dexterity-assessment.git
    cd dexterity-assessment
    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt -e .
    python -m ue_assess download-models
    python -m ue_assess serve          # then open http://127.0.0.1:8000

On Windows, use `py -3.12 -m venv .venv` and `.venv\Scripts\activate` for the third
and fourth lines.

Run the tests with `python -m pytest -q` (add `--browser` for the web app's tests
in a headless Chrome). [docs/developing.md](docs/developing.md) covers the code
layout, conventions, privacy design, the licenses of the hand models and how to add
a test. The web API is in [docs/api.md](docs/api.md).

## License

MIT. See [LICENSE](LICENSE). The models the analysis downloads keep their own licenses.
