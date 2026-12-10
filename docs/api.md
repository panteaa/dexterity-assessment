# Web API

The web app is a set of static files plus this JSON API, both served by one local
process (`python -m ue_assess serve`). The server listens on the loopback address
only, so other computers cannot reach it. Among the web pages open in a browser on
this computer, it answers only its own:

- A request must name the server as its host (`127.0.0.1`, `localhost` or `[::1]`,
  with the port it listens on).
- Its `Origin`, when the browser sends one, must be exactly that address with
  `http://`.
- Requests that the browser marks as coming from another page (`Sec-Fetch-Site:
  same-site` or `cross-site`) are refused, except a link that opens the app as a
  page of its own.

Every response forbids showing it inside another page (`frame-ancestors 'none'`,
`X-Frame-Options: DENY`), and none carries CORS headers. Programs that are not
browsers, such as `curl`, are not stopped by these checks. Nothing is sent to any
other machine.

Patient and recording ids are the names used in the results folder. They are passed
as path segments and must be URL-encoded by the client.

All times inside a recording are seconds on that recording's own timeline (zero at
its first frame), which follows the clock of its reference camera
(`calibration.reference`). Wall-clock times are ISO 8601 local time.

A number is always sent together with how far it can be trusted, as a *value*:

    {"value": 24.01, "unit": "s", "status": "estimated", "reasons": ["..."]}

`status` is `measured`, `estimated`, `unreliable` or `unavailable` (then `value` is
null); `reasons` are sentences for the clinician. See `ue_assess.model`.

## Patients and recordings

`GET /api/patients` (add `?refresh=true` to scan the data folders again now)

    [{"id": "DEMO_01", "recordings": 3, "first": "2026-11-24T12:33:01",
      "last": "2026-11-24T12:35:55", "tests": {"9HPT": 1, "BBT": 1, "FDT": 1},
      "waiting": 0, "running": 0, "failed": 0}]

`GET /api/patients/{patient}` lists that patient's recordings, oldest first.

    {"id": "DEMO_01", "folders": ["/data/DEMO_01"],
     "recordings": [{
        "id": "recording_20261124_123457-f429cd",
        "name": "recording_20261124_123457",
        "started_at": "2026-11-24T12:35:04",
        "duration_s": 26.2,
        "path_hint": "9HPT",              // the folders between patient and recording
        "cameras": 2,
        "state": "ready",                 // ready | waiting | running | failed | outdated
        "steps": {"video": {"state": "done", "message": "..."},
                  "hands": {"state": "running", "message": "", "progress": 0.4}, ...},
                                          // progress (0 to 1) only while a step runs; a failed step has its
                                          // reason as a sentence in "message" and, where the program stopped on
                                          // an error, the error's name and text in "technical"
        "task": "9HPT",                   // the test the analysis found; before that, or if it
                                          // found none, the clinician's choice; else null
        "task_hint": "9HPT",              // what the folder name suggests
        "task_source": "detected",        // clinician | detected | folder name | none
        "hand": "right", "hand_source": "detected",
        "trial_status": "completed",
        "outcome": {"label": "Time to complete", "value": 24.01, "unit": "s",
                    "status": "estimated", "reasons": ["..."]},
        "quality": "estimated",           // overall status of the quality panel; null without a result
        "older_than_review": false,       // as for the recording itself, below
        "older_than_settings": false,     // as for the recording itself, below
        "attempt": 1,                     // n-th recording of this test and hand that day
        "excluded": false, "note": ""
     }]}

`GET /api/recordings/{patient}/{recording}` returns `result.json` as written by
`ue_assess.results.assemble`, with the review as currently stored and four fields
added:

- `"state"`, as above.
- `"steps"`, the live state of every analysis step.
- `"older_than_review"`, true when the result was built from values of the test,
  hand, trial times or penalties that differ from the current review (the
  comparison and the note refuse such a result, see below). The reading of the test
  keeps the review entries it read (all five) in `task.json`, and the measures keep
  theirs (the test, the hand and the trial times) in `measures.json`, both under
  `review_read`. The result is older than the review when either differs from the
  current review.
- `"older_than_settings"`, true when the calibration was run for a reference camera
  other than the one Settings names now (the one it was run for is kept in
  `calibration.json`, under `settings_read`). The calibration and every step after
  it are then `outdated`, and so is the recording. A calibration that could not
  relate any camera to the requested one and kept another (see
  `calibration.reference` below) is not out of date for that reason.

Before the analysis has produced a result, the route returns only
`{"recording": {...}, "review": {...}, "state": "...", "steps": {...},
"older_than_review": false, "older_than_settings": false}`.

The stored result names every camera by its serial number. Whenever the server
sends a result (here, and to the comparison and the note), it adds each camera's
`name` from Settings (null without one) and replaces the serial number with the name
in every sentence and label ("camera A" for "camera 900000000001"). A name chosen or
changed in Settings therefore appears immediately, and no old name is left behind.
What the clinician entered is never changed.

The parts of a result:

    {"recording":   {"id", "patient", "name", "started_at", "duration_s", "path_hint", "task_hint", "issues": [],
                     "left_out": [{"serial", "name", "why"}]},   // cameras recorded but left out, below
     "cameras":     [{"serial", "name", "fps", "frames", "width", "height", "video", "video_fps",
                      "video_times": [...],   // time of each picture of the video, on the clock the cameras share
                      "used_for_3d",
                      "position": [x, y, z] | null,   // null for a camera not used for 3D
                      "issues": []}],
     "calibration": {"grade": "good" | "fair" | "single", "reference": "<serial>", "reports": {...}, "unlinked": [],
                     "table_confirmed": {"<serial>": true | false | null}},   // is the table a surface the hand worked on
     "hands":       [{"index", "side", "side_evidence", "seconds_in_view", "tested", "tracking": [[from, to, label], ...]}],
     "tested_hand": {"index", "side", "source": "clinician" | "detected", "detected_side"},
     "task":        null, or what the test's detector found (below),
     "measures":    [{"key", "label", "group", "value": <value>, "definition", "n", "spread", "headline",
                      "point",    // "wrist" | "center of the palm" | null: the point of the hand the value was taken
                                  // from; values taken from different points are not compared
                      "detail"}], // a fact of this recording the value depends on ("" if none), such as the
                                  // hand's length for the opening relative to it
     "curves":      {"t0", "dt", "samples", "file": "curves.f32", "shape", "dtype",   // float32 [samples, series], NaN where there is no value
                     "series": [{"key", "label", "unit", "group", "definition", "status", "reasons"}],   // column i is series[i]
                     "units": [[from, to], ...],              // the movements the measures were taken from
                     "speed": {"t0", "dt", "values": [...]}}, // the wrist's speed as a list, kept for one more version
     "cycles":      [{"n", "kind", "t0", "t1", "earliest", "latest", "site", "uncertain"}],   // one per event the score counts (below)
     "phases":      [{"t0", "t1", "kind": "movement" | "handling"}],
     "rom":         {"joints": [{"key", "label", "definition", "unit": "deg", "min", "max", "range", "typical", "n", "status",
                                 "reasons", "series": "<key of its curve>"}], "notes": ["..."]},
     "series":      {"skeleton": {"file", "shape", "dtype", "t0", "dt"}, "skeleton_quality": {...},
                     "overlay": {"<serial>": {"file", "shape", "dtype"}}},
     "quality":     {"overall": "<status>", "items": [{"key", "label", "status", "text", "affects_score", "asks"}]},
     "review":      {...}, "uncertain_mm": 15.0,
     "versions":    {"video": 1, ...},   // the code version each step ran with (workspace.STEP_VERSION)
     "schema": 1}

`cycles` has one entry for every event the score counts (a peg placed or removed, a
block carried over, a peg turned), in time order and numbered within its kind the
way the score counts them (`n`). A cycle runs from the previous counted event (`t0`;
for the first cycle, the start of the timed part, or null when that is not known) to
the event itself (`t1`). `earliest` and `latest` bound when the event could have
happened. `uncertain` is true only when the cycle's number may be in the wrong
place: the event was not seen happening, only inferred, or its span overlaps that of
the counted event before or after it. Events that are merely timed loosely (a peg
hidden by the fingers while it goes in) are not marked; the reasons of the time per
item mention that once. The joints of `rom` also appear among `measures` (group
"Range of motion": lowest, highest and range of each), and their curves among
`curves.series` (keys `rom_<joint>`).

The status message of the measures step reports how many measures and joint angles
the result holds ("23 measures, 19 joint angles").

A camera's `issues` are remarks on its files: image files listed but missing, time
stamps out of order, gaps in the video in which no frame was lost, and image files that were present but could not be decoded.
Undecodable images are counted for the color images (the preview video reads every
one, and shows a neighboring image in place of each unreadable one), for the depth
images the camera calibration needed, and for those the reconstruction of the hands
needed (no step reads every depth image). The issues are shown in the quality panel
under the camera and do not affect the score.

Nothing outside the timed part changes the score. So once the timed part is known,
unreadable color images and gaps in which no frame was lost are reported only when
they fall inside it, and the sentence says so ("3 of the camera's 640 color images
taken during the timed part could not be read; ..."). Until it is known, they are
reported for the whole recording. The depth images that the calibration and the
hands needed are reported wherever they were taken: the calibration serves the whole
recording, and the reconstruction of the hands keeps no record of when they were
taken.

Images that the reading of the test needed and did not have are reported in the
test's notes and remarks: images that could not be decoded, and frames the camera
dropped, which never reached the disk. They are reported only when they were taken
in the timed part, or anywhere while the timed part is not known. They are notes,
which affect the score, and the sentence says when ("Camera 900000000001 dropped 4
color frames and 2 depth frames during the timed part."). The exception is frames
lost in gaps of a tenth of a second or less (from the frame before to the frame
after; at 30 frames a second, gaps of one or two lost frames). Those are remarks,
because a moment in such a gap is still placed within a tenth of a second ("Camera
900000000001 dropped 2 color frames during the timed part, in gaps of a tenth of a
second or less.").

A camera with no readable color image gets no preview video and is left out of
every later step, as if the recording had been made without it. It is listed under
`recording.left_out` with the reason (`"none of its 1572 color images could be
read"`), not in `cameras`, and the quality panel's camera item says so. The analysis
then runs on the other camera alone. When no camera has a readable color image, the
video step fails.

A camera whose relation to the reference camera is graded poor is listed in
`unlinked` and not used for 3D, so with two cameras the overall grade is then
`single`. The camera's own entry in `reports` keeps its grade, which can be `poor`.
Its `position` is null, because its place in the world frame is not known.

When no camera could be related to the one Settings names, one camera is kept: the
one whose table the hand confirmed; failing that, the one that saw a hand for
longer; and on a tie, the one Settings names. If the kept camera is not the one
Settings names, it becomes the `reference`, and the report of the attempt to relate
the two is stored under the camera left out, with
`"kept": {"camera": "<serial>", "why": "table" | "hand" | "reference",
"hand_seconds": {"<serial>": 41.2, ...}}`. The quality panel's camera item names the
camera kept and why.

`task` (see `ue_assess.model.TaskResult`):

    {"task": "9HPT" | "BBT" | "FDT",
     "outcome_label": "Time to complete", "outcome": <value>,
     "counts": {"pegs_placed": <value>, ...}, "count_labels": {"pegs_placed": "Pegs placed", ...},
     "trial": {"start", "end", "start_span": [a, b], "end_span": [a, b], "start_rule", "end_rule",
               "start_source": "auto" | "clinician", "end_source", "status", "progress"},
     "attempts": [{"start", "end", "status", "progress", "by"}],   // every attempt found; `trial` is the scored one;
                           // "by": "patient", "another person" or "unknown", decided from the size of the hands
                           // where two cameras measured it
     "events": [{"kind", "time", "earliest", "latest", "site", "confidence", "hand", "evidence", "flags", "source"}],
     "site_states": {"0": [[from, to, "state"], ...]},
     "working_hand": "right", "working_hand_index": 0,
     "apparatus": {..., "display": {"sites": [[x, y, z], ...], "outline": [...], "pixels": {"<serial>": {...}}}},
     "notes": ["..."],     // on how the test was read; they can change the score, such as images the
                           // reading needed and did not have (in the timed part, once it is known),
                           // and never repeat a reason of the score
     "remarks": ["..."],   // on what cannot change it, such as another attempt in the recording, or
                           // frames the camera dropped in gaps too short to move a moment of the test
     "checks": ["..."],    // requests to check something in the video ("Please check whether both hands
                           // were used."); a check affects the score as a note does. A sentence is a
                           // note, a remark or a check, never two of them. A check about a reason of a
                           // value is that reason followed by its request, word for word.
     "selection": {"clinician", "folder_hint", "detected", "scores", "source"},
     "review_read": {"task", "hand", "trial_start_s", "trial_end_s", "penalties"}}
                           // the entries of the review the test was read with

When no apparatus was found, `"task": null` is written with only `selection`,
`notes` (why, and the images the reading did not have), `checks` (what to check in
the video) and `review_read`.

In the reasons of the score, of each count and of each movement measure, the reason
that determines the status comes first, because the app shows an unreliable or
unavailable value with only its first reason.

The quality panel lists every check, note and remark of the test under the label
"Test". A check has `key` `task_check`; a note or a remark has `task_note`. Two
items have `key` `task`: the check of which test the recording shows (when no
apparatus was found and no test was chosen), and the disagreement between folder
name and video. In a recording analyzed with one camera, the item with `key`
`cameras` says so for every result, and a note of the test that repeats it (it
begins "Only one camera") is not listed.

The overall status is the worst of the score's own status and those of the items
with `affects_score`. Checks and notes have `affects_score`; remarks do not, and
neither do the cameras' issues, hand tracking, left or right, and other hands. An
item with `asks` asks the clinician to do something: choose the hand, confirm the
test, check what the cameras see, check what the reading of the test flagged, or
check what another hand did. The app shows those at the top of the recording, under
the test and hand, regardless of `affects_score`.

"Other hands" is listed only when all of these hold:

- The reading of the test found events in the timed part (or anywhere, while the
  timed part is not known) that are not counted because another person's hand made
  them ("made by another person's hand") or a hand other than the one doing the
  test ("made by another hand").
- The test does not itself ask who did it.
- No note or remark of the test already states how many there were ("2 carries were
  made by another person's hand, ...: listed, not counted.").

What another hand did outside the timed part, most often an examiner demonstrating,
is on the timeline and in the attempts and is not reported. A hand that was merely
in view, most often the patient's own other hand at rest, is not reported either.

Once the review holds the hand or the test, the server sends the items this answers
("Left or right"; for the test, both items with `key` `task`) without `asks` and as
plain statements (below), with "Please choose the hand." and similar requests left
out. It does so even before the test has been read again with that choice, and when
that reading failed. A result read with the choice leaves the item out.

The comparison and the note (below) show each item as a statement: a request to
check something becomes the statement that the software asked for that check ("The
software asked for a check of whether both hands were used."), and a request to do
something in the app is left out.

Some events are listed but not counted in the score: one before the start or after
the end of the timed part, one of another attempt, a carry made by another hand,
one made by a hand that is clearly another person's, a block that came over while
the fingertips stayed on the near side. Such an event has `evidence.counted` false
and `evidence.why_not_counted`, one short phrase that reads after "Not counted in
the score: " ("before the start of the timed part", "made by another hand", "made
by another person's hand"). An event without `counted` counts. An event's `flags`
are remarks on the event itself (seen by one camera only, the hand stayed at the
hole), whether it counts or not; the reason it does not count is never among them.

`site` and the keys of `site_states` are positions in `apparatus.display.sites`,
counted from 0. A hole or peg place is shown to people as that position plus one, and
sentences written by the server (notes, reasons, progress) already count from 1.

`GET /api/recordings/{patient}/{recording}/file/{name}` serves one file from the
recording's result folder. Only the preview videos (`video_<serial>.mp4`) and the
binary series named in the result (`skeleton.f32`, `skeleton_quality.u8`,
`overlay_<serial>.f32`) are allowed. Range requests are supported, so the browser can
seek in the videos. The binary files are little-endian arrays without a header, with
the shape and type the result states.

## Clinician review

`PUT /api/recordings/{patient}/{recording}/review` stores what the clinician entered
for a recording and answers `{"saved": true, "review": {...}, "analysis_queued": ...}`.

The analysis reads five entries: the test, the hand, the start and the end of the
trial, and the penalties. When one of them has changed and the recording has been
analyzed as far as the skeleton, the two quick steps that depend on it (reading the
test, computing the measures) are marked as waiting and queued to run again, and
`analysis_queued` is true. Until they have run, the recording is not ready. For a
recording not analyzed that far, nothing is queued. An analysis that is already
queued or running reads the change when it reaches the test (`analysis_queued` is
then true); otherwise the change is read when the recording is next analyzed
(`analysis_queued` is false). A note, a mark, an exclusion or a clinician's score
does not start anything.

A number that is not finite (`Infinity`, `NaN`) is refused with 422 like any other
invalid entry. The body replaces the stored review:

    {"task": "9HPT" | null,              // overrules detection and folder name
     "hand": "left" | "right" | null,    // tested hand
     "trial_start_s": 3.2 | null,        // overrules the automatic start
     "trial_end_s": 24.9 | null,
     "penalties": null | {"supination": 0, "board_touch": 0, "drop": 0},
                                         // FDT: how often each happened; null = not entered
     "clinician_score": {"value": 21.3, "unit": "s", "method": "stopwatch"} | null,
     "excluded": false,                  // leave this recording out of comparisons
     "note": "free text",
     "marks": [{"t": 12.4, "label": "dropped a peg"},
               {"t": 14.0, "t_end": 16.5, "label": "regrasped twice", "kind": "regrasp"}],
     "reviewer": "name or initials"}

A mark is a moment (`t`) or, with `t_end`, a span of the timeline; `t_end` must come
after `t`. `kind` is a short tag of the clinician's own (at most 30 characters). Both
are optional, and a mark without them is stored as `{"t", "label"}` alone.

The trial's start and end and the marks (`t` and `t_end`) are seconds on the
timeline of the result on screen, which follows its reference camera's clock. The
stored review records that camera as `"timeline_camera"` whenever these times are
new or changed, and otherwise keeps the camera it had recorded.

When a later calibration has another reference camera, it shifts the times by the
offset between the two clocks (the mean of what the two calibrations measured, when
both related the two cameras) and records the new camera. The times then keep
pointing at the same moments, and return to their exact values if the reference is
changed back. Times saved while the result on screen was older than the calibration
are shifted in the same way when the test is next read. If the cameras are on the
computer's shared clock and neither calibration related them, they differ only by
the milliseconds each takes to deliver a picture, and the times are kept. Without a
shared clock and without a measured offset, the times are kept, `"timeline_camera"`
still names the old camera, and the reading of the test asks the clinician to check
them on the timeline.

The automatic values are kept; the result shows both. To have another attempt in the
recording scored, set `trial_start_s` and `trial_end_s` to that attempt's start and
end.

`GET /api/recordings/{patient}/{recording}/marks.json` and `.../marks.csv` return the
clinician's marks together with the events the software found, as a file to keep
(`Content-Disposition: attachment`). The JSON:

    {"recording": "<id>", "started_at": "2026-11-24T12:35:10" | null,
     "test": "9HPT" | null, "hand": "right" | null,
     "timeline_camera": "<serial>" | null,   // the camera whose clock every time follows
     "events_current": true,                 // false when the events are of an analysis older than the review, or not complete
     "trial": {"start": 2.5, "end": 26.55, "status": "completed"} | null,
     "marks": [{"t", "label", "t_end"?, "kind"?}],                       // by time
     "events": [{"kind", "time", "earliest", "latest", "place", "hand",  // by time; place counts from 1
                 "confidence", "counted", "why_not_counted", "flags", "source"}]}

The CSV has one row per mark and per event, by time, with the columns `source`
(`clinician` or `software`), `kind`, `time_s`, `end_s`, `label`, `earliest_s`,
`latest_s`, `place`, `hand`, `confidence`, `counted` (`yes`/`no`), `why_not_counted`,
`flags`. `place` is the hole, peg place or compartment numbered from 1, as in the
app, in both the CSV and the JSON. The CSV is UTF-8 and begins with a byte-order
mark, so that Excel reads accented letters in a label; a program that reads it
should open it as `utf-8-sig`. A label or kind that begins with `=`, `+`, `-` or `@`
(also after spaces), or with a tab or a line break, is written with a leading
apostrophe, so that a spreadsheet shows it as text. A recording that has not been
analyzed has its marks and no events. Both files contain what the clinician typed
and stay on this computer unless the clinician moves them.

`GET /api/patients/{patient}/interpretations` returns what the clinician wrote on the
Note page, per selection of recordings:

    {"<ids, sorted, joined by spaces>": {"recordings": ["id", ...], "text": "...",
                                         "reviewer": "...", "updated": "2026-12-02T10:15:00"}}

`PUT /api/patients/{patient}/interpretations` with
`{"recordings": ["id", ...], "text": "...", "reviewer": "..."}` stores the text for that
selection (the same recordings in any order are the same selection), or removes it
when the text is empty, and returns the whole map.

`GET /api/patients/{patient}/reports` returns the reports the clinician kept, one per
format and selection of recordings:

    {"<format> <ids, sorted, joined by spaces>": {"recordings": ["id", ...], "format": "soap",
        "text": "...", "edited": true, "reviewer": "...", "updated": "2026-12-07T10:15:00"}}

`PUT /api/patients/{patient}/reports` with
`{"recordings": ["id", ...], "format": "soap" | "dap" | "narrative" | "bullets", "text": "...", "edited": false, "reviewer": ""}`
stores that text (at most 20,000 characters) for that format and selection, replacing
the one kept before, or removes it when the text is empty, and returns the whole map.
`edited` is the app's own record of whether the clinician changed the text the
software wrote. The text is stored as sent; the server does not check it against the
results. At most 200 reports are kept for a patient. When one more would exceed
that, the oldest ones not marked `edited` are dropped to make room. A report marked
`edited` is never dropped to make room, so with 200 edited reports the request is
refused (409) with a sentence that says how to remove one.

Reports, interpretations and the chat thread are files in the patient's folder of the
results library, each written whole (a temporary file renamed into place).

## Processing

`POST /api/recordings/{patient}/{recording}/process` with body `{"from": "hands"}`
(optional, one of `video`, `hands`, `calibration`, `skeleton`, `task`, `measures`;
omit it to run only what is missing) queues the recording.
`POST /api/patients/{patient}/process` queues every recording of the patient that is
not up to date, including one whose result is older than the review.

When the result is older than the review (`older_than_review`), both routes analyze
it again from the step that read the older review (`task` or `measures`) or from an
earlier one, even when only a later step was requested or is out of date. Otherwise
the measures, computed alone, would stamp the result with the current review
although its test was read with an older one. The command line's `process` does the
same regardless of `--only` and `--redo`. A line before the run announces such a
step, unless an earlier step runs first, and the step's message starts with the same
reason: which entries of the review changed since it last ran, or that it was last
run by an earlier version of the software. This also applies when the step was going
to run anyway, because it was requested or left waiting by a correction saved in the
app.

A result older than the settings (`older_than_settings`) is analyzed again in the
same way from the calibration, the earliest step that depends on the reference
camera. The reason given is that the reference camera chosen in Settings changed
since the step last ran.

`GET /api/jobs` returns the queue:

    {"running": {"patient": "...", "recording": "...", "step": "hands", "progress": 0.42},
     "queued": [{"patient": "...", "recording": "..."}],
     "recent": [{"patient": "...", "recording": "...", "ok": true, "message": "..."}]}

A job that failed has `"ok": false`, a plain sentence in `message` (the same
sentences as a failed step: see `steps` above) and the error itself in `technical`.

One recording is processed at a time. When a recording's camera calibration is
done, another recording of the same day that could not relate its cameras and may
now borrow a relation from it is sent back to calibration and queued as well.

## Comparison and note

`/api/compare`, `/api/report`, `/api/chat` and `/api/ask` use only recordings whose state is
`ready` and whose results were built from the clinician's current corrections. For
any other recording they answer 409 with one sentence per such recording. The
sentence names the recording by its date and time, as the note does ("the recording
of Nov 24, 2026 at 12:35"), and says why and what to do. The possible reasons: it is
being analyzed; its analysis is not complete or failed; it was analyzed by an
earlier version of the software; or its test, hand, trial times or penalties were
changed after its results were computed, other than through the review route above
(processing it with `{"from": "task"}` then reads the test again). A recording that
is queued counts as being analyzed.

`POST /api/compare` with `{"patient": "...", "recordings": ["id", ...]}` returns the
selected recordings side by side, grouped by test, hand and score:

    {"groups": [{"task": "9HPT", "hand": "right", "outcome_label": "Time to complete",
                 "recordings": [{"id", "name", "started_at", "quality", "trial_status", "excluded", "clinician_score"}],
                 "rows": [{"key": "score", "label", "unit", "group", "headline", "better": "lower" | "higher" | null,
                           "diagnostic",   // a count that describes the recording or the evidence, not the patient
                           "definition",   // measure rows only
                           "details",      // measure rows only: each recording's detail of the measure ("" if none)
                           "points",       // movement-measure rows only: the point of the hand of each value
                           "values": [<value> | null, ...],
                           "base",         // place of the value the others are compared with, or null
                           "change": [null | {"absolute": -6.0, "percent": -20.0}, ...]}],
                 "measurement_error_note": "..."}],
     "notes": ["..."]}

Recordings of one test and hand that were scored differently (blocks counted over
another length of time) have different scores and form separate groups, and `notes`
says so. A change is counted from the recording at `base`: the first of the group
that has a usable value and is not excluded.

The score, and for the Functional Dexterity Test the row
`count.total_with_penalties_s`, is trusted no further than the quality items with
`affects_score` that found something. Its status is the worst of theirs and its own,
and their sentences are among its reasons, as statements (above), so a score those
checks find unreliable is not compared. The reasons that determine the status come
first: the checks worse than the score's own status, then its own reasons, then the
other checks. A reason of the score that such a check repeats (the check is that
reason followed by its request) appears once, as the check, in the reason's place.
In a recording analyzed with one camera, the score's own sentences on what that
camera alone could not do (they begin "Only one camera") are left to the `cameras`
item.

A movement measure taken from a different point of the hand than the value at
`base` is not compared, and `notes` names the points. When any recording has a
clinician's own score, a row with key `clinician_score` (label "Clinician's own
score") follows the score. Only the test score, the clinician's own score and the
Functional Dexterity Test's total with penalties have a better direction; those
three rows are also headline rows.

`POST /api/report` with
`{"patient": "...", "recordings": ["id", ...], "format": "soap" | "dap" | "narrative" | "bullets", "prose": false, "rom": true}`
returns a note built from those recordings. `rom` says whether the note has a
range-of-motion section. When `rom` is omitted, the section is included for one
recording and left out for several. The findings are sentences written by code.
When `prose` is true and a local language model is set up, the model writes the end
of the report (assessment and plan) from those findings; its text is used only if it
passes the check described below.

    {"patient": "...", "generated": "2026-12-01T14:40:00",
     "recordings": [{"id", "name", "started_at", "when": "Nov 24, 2026, 12:35 PM", "task", "hand"}],
     "sentences": [{"id": "s1", "section": "Scores",
                    "text": "Time to complete in the recording of Nov 24, 2026, 12:35 PM: 24.05 s (estimated).",
                    "short": "Time to complete: 24.05 s (estimated).",
                    "recordings": ["<id>"]}],
     "tables": [{"title": "...", "columns": [...], "rows": [[...]]}],
     "prose": null | {"text": "...", "model": "...", "sentences_kept": 9, "sentences_replaced": 1,
                      "status": "checked" | "unavailable" | "failed", "detail": "..."},
     "notice": "Research measurement tool, not a medical device. ...",
     "format": "soap",
     "sections": [{"key": "o", "title": "Objective", "source": "software" | "model",
                   "layout": "paragraph" | "list",
                   "sentences": [{"text": "Recording of Nov 24, 2026, 12:35 PM: Nine-Hole Peg Test, right hand.",
                                  "refs": [{"recording": "<id>"}], "detail": "", "role": "lead"},
                                 {"text": "Time to complete: 24.05 s (estimated).",
                                  "refs": [{"recording": "<id>", "t": 2.5, "measure": "score"}],
                                  "detail": "Estimated: After bringing the last peg, the hand stayed over the dish for 0.6 s. ..."}]}],
     "check": {"status": "passed" | "removed" | "flags" | "skipped", "items": ["..."], "removed": 0},
     "model": "qwen3:8b" | null}

`sections` is the report in the requested format, in order; an empty section is left
out:

| format | sections (`key`) |
| --- | --- |
| `soap` | `s` Subjective (what the clinician typed), `o` Objective, `rom` Range of motion, `a` Assessment, `p` Plan |
| `dap` | `d` Data, `rom`, `a` Assessment, `p` Plan |
| `narrative` | `findings`, `rom`, `interpretation` |
| `bullets` | `findings`, `rom`, `assessment`, `next_steps` |

The findings (`o`, `d`, `findings`) are kept short. With several recordings they
begin with what changed between recordings of the same test and hand, in sentences
that name both recordings. Then each recording has one sentence that names it, with
its test and hand (`role: "lead"`; no other sentence has a `role`). After it comes
one short sentence per fact, without naming the recording again: how the test ended,
the score, the headline measures, and what the quality checks found that limits the
score. A value comes with its unit and, unless it is simply measured, its status.
`detail` (a string, empty when there is nothing) holds what the sentence leaves out,
for the app to show on demand: how many values the number summarizes, their
interquartile range, and the reasons of an estimated value. The reasons of a score
that is unreliable or unavailable stay in the text. For one recording, the findings
and the range of motion together come to about 150 words.

The `rom` section is included only when the request's `rom` is true (or omitted
with one recording selected) and a recording's result lists joints (`rom.joints`).
It is short. There is one line each for wrist flexion and extension, wrist
deviation, the turn of the palm and the thumb-index web angle ("Wrist flexion and
extension: about -23 to 11 degrees (estimated)."), each only when its range is
measured or estimated. There is one line for the fingers' knuckles ("Finger flexion
at the knuckle (MCP): index 35 to 63, middle 30 to 70 degrees (estimated)."). A
line has one ref per joint, and its `detail` begins with what its sign means. A
closing line names those of these joints that are unreliable or not available and
says that the other joints are on the Range of motion tab; it may have no refs.
With several recordings, each recording's lines follow its lead sentence.

`layout` says whether the sentences read as a paragraph or as a list. With one
recording selected, the software's assessment and plan do not name the recording
again.

Each sentence has `refs`. Code computes them, including for a sentence the model
wrote: the `recording` it is about, `t` (seconds on that recording's timeline) when
it is about one moment or one trial, and `measure`, which is `"score"`,
`"count.<name>"` or the `key` of a measure. A sentence about a change between two
recordings has one ref for each. A sentence that refers to nothing has an empty
list.

The findings sections always have `source: "software"`. The assessment states, in
the software's words, the score of each test and hand: how it changed from the first
recording it can be compared with, or its value when there is nothing to compare.
The plan lists what to look at in each recording (the timed trial of a score that is
estimated or unreliable, the events the detector was less sure of, what the quality
checks asked to be checked) and which test would have to be recorded again before a
change can be established. Neither judges a result beyond the direction of a score.

With `prose: true` those end sections may be written by the model (`source:
"model"`, and `model` names it). The model runs on this computer only: the address
in Settings must be a loopback address and the model must be installed there, not a
cloud model. It receives fixed instructions, the findings and the software's draft
of the end. The recordings are called "recording A", "recording B" in the order
they were made, so it receives no patient name, no recording name, no date, and
nothing the clinician typed.

Code then checks the model's text:

- Every number must be one the findings give for the recording the sentence names,
  under the name the findings give that value and with its status word (estimated,
  unreliable).
- A sentence about two recordings must be one the software wrote.
- No wording of diagnosis, cause, prognosis, treatment, reference values, the
  patient's history or judgment may be added.
- Each plan item must begin as something to look at in the recordings or to record
  next time.

If the text fails, the model is asked once more; after a second failure the
software's own wording is used. A text that passes is then compared, sentence by
sentence, with the software's sentences. A sentence of the assessment must share
most of its words with the findings for the recordings it names. A plan item must
share most of its words with the software's own plan or with what the findings flag
for those recordings (a value that is estimated, unreliable or unavailable, a
reason, a check that could not be made). A sentence that does not is removed, and
its text is not returned. If no plan item is left, the plan section is the
software's (`source: "software"`); if nothing of the assessment is left, the text
counts as failed.

`check` says what happened:

- `passed`: the model's text is shown as written. `items` says what was checked and
  whether a first attempt was discarded.
- `removed`: the text is shown without `removed` sentences; the second of `items`
  says so.
- `flags`: the model's text was not used. `items` says why, and the sections are the
  software's.
- `skipped`: the model was not asked or could not be; `items` gives the reason.

The check compares words and numbers. It cannot tell whether a sentence built from
the right ones says something else, and `items` says that too.

A request without `format`, as sent by the note page of earlier versions, gets the
narrative report with the software's own end, and `prose: true` then returns the
summary paragraph in `prose`; with a `format`, `prose` is null.

Every sentence names the recording it is about (`text`), so that it can be read on
its own. `short` is the same sentence without that name, for showing under a heading
for its recording (`recordings` says which; `when` is how the note names each
recording).

Each fact appears once. The items of the quality panel are under "What limits
trust" (those that affect the score) or "Also noted". The reasons under "Scores" are
only those from the reading of the test that no item already covers, either as a
statement or by repeating the reason. In a recording analyzed with one camera, the
`cameras` item also replaces the sentences of the score and the counts on what that
camera alone could not do. An item that gives a reason of a score or count is also
treated as being about that value, for the summary and for a question about it.

The tables show the change of the scores (the software's, the clinician's own and,
for the Functional Dexterity Test, the total with penalties), of the counts that
describe the patient's performance, and of the headline measures between recordings
of the same test, hand and score, when there are at least two.

`POST /api/ask` with `{"patient": "...", "recordings": ["id", ...], "question": "..."}`
finds the sentences of the note that the question is about. `facts` are those
sentences as written by code. `answer` is the local language model's rewording of
them, when a model is set up and its rewording passed the same check:

    {"answer": "...", "facts": ["..."], "status": "checked" | "unavailable" | "failed", "detail": "..."}

The question itself is never sent to the language model, and neither are names,
dates or anything the clinician typed. This route serves the question box of the
note page of earlier versions; the chat replaces it.

### Chat

`POST /api/chat` with

    {"patient": "...", "recordings": ["id", ...], "question": "...",          // at most 500 characters
     "history": [{"role": "clinician" | "assistant", "text": "..."}]}         // optional: earlier turns, oldest first

answers a question about the selected recordings and adds the question and the
answer to the patient's thread:

    {"answer": "In the recording of Nov 24, 2026, 12:35 PM, the time to complete was 24.05 s (estimated).",
     "refused": false,
     "status": "answered" | "replaced" | "facts" | "nothing" | "refused",
     "reason": null | "clinical" | "other_patients" | "instruction" | "check",
     "detail": "...",                       // one or two sentences on where the answer came from
     "facts": ["..."],                      // the software's sentences the answer is based on
     "refs": [{"recording": "<id>", "t": 2.5, "measure": "score"}],
     "focus": {"recordings": ["<id>"], "measures": ["score"]},
     "model": "qwen3:8b" | null,
     "notice": "Your question is sent to the language model on this computer, ..."}

What happens to a question, in this order:

1. Code refuses it (`status: "refused"`) when it asks for a diagnosis, a cause, a
   prognosis, advice on treatment or a judgment against what is normal
   (`reason: "clinical"`), asks about other patients or groups (`"other_patients"`),
   or is worded as an instruction to the model (`"instruction"`). Nothing is sent to
   the model for such a question. A question about the recording itself ("Was
   anything wrong with the cameras?", "Is the tracking good enough?") is not such a
   judgment and is answered.
2. Some questions are answered by code (`"facts"`, `model: null`) and not sent to
   the model. `detail` says that the software answered. These are:
   - what a measure means (the software's own definition);
   - what the clinician typed (the stored entries);
   - a comparison when the selection holds nothing that can be compared ("Only one
     recording is selected, ..." or "The software states no change between these
     recordings: ...", followed by each recording's score);
   - a summary that names nothing in the selection (each recording's test and
     score);
   - how far a result can be trusted, asked without naming a measure (for each
     recording asked about: the status of its score with the overall rating of the
     quality checks, and what limits trust in it);
   - which measures changed most between the recordings (the three largest changes
     in percent that the software states, by name);
   - which values are estimated or unreliable (their names, one recording at a
     time, the first six and how many more);
   - which single pegs, blocks or turns took longest (the software's sentence with
     the three longest, each with its number and its time on the recording, or a
     sentence saying that the results hold no time for each single one);
   - a value that is unavailable in every recording asked about (the answer says
     so, with the reason).
3. Otherwise, when a local language model is set up, the question goes to it with
   fixed instructions, the definitions of the measures in question and the
   software's sentences on what the question names. These sentences are chosen
   before anything is counted against the size limit. They cover the measures the
   question names ("how fast" is the peak speed; "how the score changed" is the
   software's sentence on that change and nothing else), each under the line that
   says which test its recording shows. Only a question that names nothing gets the
   findings of the report. The model also gets, when the question asks about them:
   the longest or the shortest single movements; when the timed trial started and
   ended (with who or what set each moment, and how uncertain it is); and, for a
   question about how sure a named measure or score is, how far each score can be
   trusted and what limits it.

   The answer is checked like the end of a report (numbers, names of values,
   comparisons, banned wording). A value keeps the status word the software gives
   it, once per value, and no value may be called estimated or unreliable unless
   the software calls it that. A sentence saying that the results hold nothing is
   removed from an answer that otherwise says something. An answer may not repeat
   the rules the model was given; wording it shares with the software's sentences
   or with the example in its instructions does not count as repeating them. If
   the answer fails, the model is asked once more.

   The outcomes:
   - `"answered"`: the model's answer passed.
   - `"replaced"`: it failed twice, and the software's sentences on the question
     are returned instead, with the reason in `detail`.
   - `"refused"` with `reason: "check"`: it failed twice and the software has no
     sentences on the question, or the answer repeated the model's rules. The
     `answer` then says that the question was sent and the reply not shown, and
     `model` names the model that was asked. (`reason: "instruction"` is only ever
     the refusal of step 1, where nothing was sent.)
4. Without a usable model, or when the model finds no answer, the answer is the
   software's sentences on what the question names (`"facts"`), or a statement
   that the results hold nothing on it (`"nothing"`). At most six sentences are
   returned, those closest to the question first (a value before its reasons, the
   score and the headline measures before the rest), with a sentence saying how
   many more there are; `facts` holds the same six.

Code computes `refs` and `focus` from the question and the answer; they are never
taken from the model. `focus` names the recordings and measures to bring forward in
the app, and `refs` the places the answer's sentences refer to.

Privacy. The model is the one named in Settings and runs on this computer; the same
conditions as for the report apply, and nothing leaves the computer. What the
software itself sends contains no patient name, no recording name and no date (the
recordings are "recording A", "recording B" in the order they were made), and
nothing the clinician typed into a note, a mark or a score. The question is sent as
typed, and so are the earlier turns passed in `history` (a turn that still contains
a date or reads as an instruction is left out). The software removes from the
question any name of the patient or of a recording that it knows, but it cannot
recognize other names: a clinician who types one sends it to the local model.
`notice` is the sentence that tells the clinician this, and it belongs next to the
question box.

`GET /api/patients/{patient}/chat` returns the patient's thread, oldest turn first,
and `DELETE` empties it; both answer `{"turns": [...], "notice": "..."}`. The thread
is kept in the patient's folder of the results library, never in the browser, and
holds its last 40 turns:

    {"role": "clinician", "text": "...", "at": "2026-12-07T10:15:00", "recordings": ["id", ...]}
    {"role": "assistant", "text": "...", "at": "...", "refused", "status", "detail", "reason", "facts", "refs", "focus", "model"}

## Settings and system

`GET /api/settings` and `PUT /api/settings` read and write `settings.json`. A `PUT`
is refused (422, with the reasons as sentences in `detail`) when:

- a setting is unknown, missing or of a different type than below (only
  `reference_camera`, `camera_names`, `marker_check_line_mm`, `bbt_seconds`,
  `fdt_time_limit_s` and `reviewer` may be omitted, and then get their defaults);
- a folder is not a full path;
- the results folder is a data folder, lies inside one or contains one, or lies
  inside the program's folder anywhere but its `library` folder;
- a number is out of bounds (`frame_stride` 1 or 2, `marker_check_line_mm` 80 to
  120, `bbt_seconds` 10 to 600, `fdt_time_limit_s` 10 to 3600);
- `reviewer` is longer than 80 characters;
- `reference_camera` has spaces around it;
- a camera's name is longer than 30 characters, is not on one line, or is also
  another camera's name.

The settings:

    {"data_folders": ["/data"], "library_folder": "...", "models_folder": "...",
     "frame_stride": 1, "use_second_hand_model": true,
     "reference_camera": "",        // serial number; "" for the camera of each recording whose serial
                                    // number sorts first
     "camera_names": {"<serial>": "A"},   // optional, at most 30 characters, on one line, each its own
     "marker_check_line_mm": 100.0,
     "bbt_seconds": 60.0, "fdt_time_limit_s": 120.0,
     "reviewer": "", "ollama_url": "http://localhost:11434", "ollama_model": ""}

Each field is described in `ue_assess.config.Settings`. Settings files written
before Dec 6, 2026 label each camera `"front"` or `"side"` (`camera_roles`). Such a
file is still read, and a `PUT` in that form is accepted: the camera labeled front becomes
the reference camera, and no names are set. If two cameras are labeled front, the
one whose serial number sorts first is used, never one chosen by the order of the
file, and `settings_notes` below says so until the settings are saved again.

`GET /api/system` reports what is installed and found:

    {"version": "0.1.0", "tests": ["9HPT", "BBT", "FDT"],
     "cameras": ["900000000002", "900000000001"],       // serial numbers seen in the recordings
     "settings_notes": [],                               // how settings.json was read, where the user should know
     "models_missing": [], "data_folders": [{"path": "...", "exists": true}],
     "library": {"path": "...", "writable": true},
     "language_model": {"configured": "", "reachable": false, "available": []},
     "can_quit": false}                                  // true when the installed app's launcher runs the server

`GET /api/models` reports the files of the hand models in use (both models, or the
first alone when `use_second_hand_model` is off):

    {"folder": "...", "missing": ["hand_landmarker.task"],
     "files": [{"name", "megabytes", "terms", "present"}],
     "download": {"state": "idle" | "running" | "done" | "failed", "fraction": 0.4,
                  "file": "...", "index": 1, "count": 3, "problems": ["..."]}}

`POST /api/models/download` starts fetching the missing files from their publishers
in the background and answers like `GET /api/models`. This is the only thing the
software does on the internet. A file whose SHA-256 checksum differs from the tested
one is not kept.

`POST /api/models/copy` with `{"folder": "<full path>"}` is for a computer without
internet: it copies the tested files from that folder (a USB stick, a shared drive)
into the models folder. A relative path, a folder that cannot be read, a missing
file or a file whose checksum differs returns 422 with a sentence for each problem;
the good files are still copied. Both routes answer 409 while a download or a copy
is in progress.

Two more routes exist only when the installed app's launcher runs the server.
`GET /api/app` answers `{"name": "Dexterity Assessment", "version", "pid"}`; a second
start of the app uses it to find the one already running. `POST /api/quit` answers
`{"quitting": true}` and then stops the app.
