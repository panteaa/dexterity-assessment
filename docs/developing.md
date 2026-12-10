# For developers

## Install from source

You need Python 3.12. The software was developed and tested on macOS (Apple
silicon).

    git clone https://github.com/panteaa/dexterity-assessment.git
    cd dexterity-assessment
    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt -e .
    python -m ue_assess download-models

`requirements.txt` holds the exact versions the software was tested with. The last
command downloads the two hand models (67 MB) from their publishers and checks
them; it and `pip install` are the only steps that use the internet.

The program has to run from its clone, installed with `pip install -e .` as above,
because the web app, `settings.json`, the results folder and the model files live in
the clone, next to `src/`. A regular `pip install` copies only the Python package,
without them, and that copy refuses to load.

## Run

    python -m ue_assess serve                     # the app, at http://127.0.0.1:8000
    python -m ue_assess list                      # patients and recordings, with the state of each
    python -m ue_assess process [patient ...]     # analyze what is not up to date
    python -m ue_assess process --redo task       # read the tests again, keeping the slow steps
    python -m ue_assess marker-board board.svg    # the optional printed marker board

`docs/marker-board.svg`, which the user guide links to, is the output of the last
command. Regenerate it whenever the board changes.

The app's Settings page writes `settings.json` at the top of the clone. Set the
environment variable `UE_ASSESS_SETTINGS` to use another settings file, for example
to try things on a copy of the results.

An optional local language model (through [Ollama](https://ollama.com)) can write
the closing part of a report (assessment and plan, or interpretation) and word the
chat's answers. Apart from the clinician's question in the chat, the model receives
only sentences that code has written. What it writes is checked against those
sentences (numbers, names of values, status words, banned wording) and replaced by
the software's own wording when the check fails. The model is used only if it runs
on this computer, and the app is complete without it. [assistant.md](assistant.md)
describes this for clinicians and [api.md](api.md) describes the routes.

## Tests

    python -m pytest -q

The web app has tests of its own that run it in a headless Google Chrome or
Chromium (or the browser program named in the `UE_ASSESS_CHROME` environment
variable). They run only with `--browser`, and are skipped with a reason when no
such browser is installed. They serve the app on a free port, so they can run while
the app is open:

    python -m pytest -q --browser tests/test_webapp.py tests/test_webapp_patient.py

`test_webapp.py` covers the recording page and the frame of the app;
`test_webapp_patient.py` covers the patient's page and the Assistant.

## Layout of the code

    src/ue_assess/
        config.py            settings of one installation
        model.py             the vocabulary of results: values, events, trials, measures
        pipeline.py          the six steps and their order
        workspace.py         the results folder of one recording, and the state of each step
        io/                  reading recordings, scanning the data folders, preview videos
        geometry/            camera model, table plane, relating the two cameras, triangulation
        pose/                the hand models, and joining their detections into 3D hands
        tasks/               one module per test: nhpt.py, bbt.py, fdt.py
        measures.py          movement measures
        curves.py            the curves of the timeline, cycles and phases; how the joint angles are
                             filtered, summarized and trusted
        rom.py               range of motion: joint angles from the skeleton, and the forearm's
                             direction fitted to the depth pictures for the wrist's angles
        results.py           gathers everything the app shows for a recording
        compare.py           recordings of the same test and hand side by side
        report.py            the report in its four formats, the check of what a local language
                             model wrote, and the safeguards that keep the model on this computer
        chat.py              the chat: what is refused, what is sent to the model, the check of
                             its answer, and the stored thread
        server/              the local web server (API in docs/api.md) and its job queue
        launcher.py          the installed app: one copy at a time, the browser, the Dock or tray icon
    webapp/                  the app: plain HTML, CSS and JavaScript modules, no build step
        index.html, app.css  the frame of every page; the styles of the shared parts and the recording page
        css/                 the styles of the patient's page and of the Assistant
        js/                  main.js, router.js, api.js, store.js; dom.js (elements, tabs, popovers),
                             tip.js (hover help), trust.js (how a status is shown)
        js/views/            one module per page: patients, patient, recording, settings, setup
        js/recording/        the parts of the recording page: stage, scene3d, playback, timeline,
                             curves, scorecard, measures, annotations, panels, sheet
        js/patient/          the parts of the patient's page: overview, trends, measures, rows
        js/assistant/        the report and chat panels, used by both pages
    tests/                   unit tests on synthetic recordings (tests/synthetic.py)
    docs/                    the user guide and the technical reference

A recording goes through six steps, each of which can be run again on its own:

| step | what it produces |
|---|---|
| video | one preview video per camera |
| hands | where each hand is in each camera's pictures, from two independent hand models |
| calibration | where the table is and how the two cameras are placed relative to each other, from the recording itself |
| skeleton | each hand's 21 joints in 3D over time, with an error estimate per joint |
| task | which test it is, where the apparatus is, what happened, the score |
| measures | movement measures, the curves of the timeline, joint angles, and the files the app reads (`result.json`, `curves.f32`) |

Further reading: [how-it-works.md](how-it-works.md) for each step,
[tests.md](tests.md) for how each test is read, [measures.md](measures.md) for each
movement measure, [recording-setup.md](recording-setup.md) for the recording format,
[api.md](api.md) for the web API, and [webapp/README.md](../webapp/README.md) for
the app.

Conventions used throughout:

- A number shown to a clinician is a `Value`: number, unit, status, reasons.
- An event carries the time span the evidence allows, not only an instant.
- A threshold is a named constant with a comment that says where its value comes
  from: the measured geometry of the apparatus, the noise of the sensor, or the
  rules of the test. If the value is a convention of this software instead, the
  comment says so.
- Lengths are meters, times are seconds on the recording's own timeline, and the
  world frame is the table (z up).

## Adding a test

A test is one module in `src/ue_assess/tasks/` with two functions, `locate(scene,
skeleton)` and `analyze(scene, skeleton, apparatus, review, rules)`. `locate` finds
the apparatus and reports how sure it is; `analyze` returns a `TaskResult`. The
measures, the comparison, the report and the app all read the `TaskResult`. Some
facts about each test are listed per test elsewhere: its name, its folder names, the
events that complete one item, and how its score is compared. A new test needs an
entry in each of these places:

- `tasks/__init__.py`: `MODULES` (the module) and `NAMES` (the test's full name);
  `COUNT_LABELS` for any count the test reports next to its score.
- `io/data_folders.py`: `TASKS` and `_TASK_PATTERNS`, the folder names that hint at
  the test.
- `measures.py`: `CYCLES`, the events that complete one item (without an entry,
  there is no time per item and no hand opening per cycle); `HEADLINE`, the measures
  on the first screen; and `IN_PLACE` if the hand stays in one place.
- `compare.py`: `SCORE_DIRECTION`, `MEASUREMENT_ERROR_NOTES`, and `SCORE_COUNTS` or
  `DIAGNOSTIC_COUNTS` where a count is the score in another form or describes the
  recording rather than the patient.
- `report.py`: `TEST_WORDS`, the words a question can use to name the test.
- `model.py`: the event kinds in the docstring of `Event`.
- `webapp/js/format.js`: the test's name in the app, and what its holes, peg places
  or compartments are called.
- `webapp/js/recording/scorecard.js`: the unit of the clinician's own score before
  the recording has a score to take it from (blocks for the BBT, seconds for the
  others).

A test whose rules add penalties lists them in `PENALTY_S` in its module, with the
seconds each one adds. Only the FDT's penalties can be entered by the clinician;
they are in `Penalties` in `server/app.py`, in `COUNT_LABELS` and in
`webapp/js/recording/scorecard.js`.

## Privacy

Recordings of patients never leave the computer. The server listens on the loopback
address only and answers only its own pages: requests from other sites, and from
other programs' pages on this computer, are refused, and the app cannot be shown
inside another page. It has no login because it is not reachable from the network.

Nothing is sent anywhere: no analytics, no usage logging, no cloud model. Apart from
the download of the model files, nothing in the program contacts the internet.
onnxruntime, which runs one of the hand models, sends usage reports to Microsoft
unless told not to (seen with the tested version on macOS). The program sets
`ORT_DISABLE_TELEMETRY=1` before loading it (`ue_assess/config.py`), so it sends
none. Whether the Windows build of onnxruntime reports its use, and whether it
honors this setting, has not been checked.

The optional language model is reached only on this computer. What the software
itself sends to it contains no patient name, recording name or date. The clinician's
question in the chat is sent as typed, and the app says so next to the question box.

The results folder holds preview videos, everything derived from the recordings, and
what the clinician entered (corrections, notes, marks, edited reports, the chat's
thread), so it needs the same protection as the recordings themselves.
`settings.json` and the results folder are excluded from git.

## Models and licenses of what it uses

The hand models are downloaded, not included:

- MediaPipe Hand Landmarker (Google), Apache License 2.0.
- RTMDet-nano hand detector and RTMPose-m hand keypoints (OpenMMLab, MMPose
  project), code under Apache License 2.0. Some of the hand datasets the RTMPose
  weights were trained on restrict use to research; check their terms before any
  commercial use.

The preview videos are encoded with the ffmpeg program that the `imageio-ffmpeg`
package provides.
