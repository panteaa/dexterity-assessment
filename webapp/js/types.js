/**
 * Shapes of the data the server sends, including parts the app does not show
 * (the calibration's figures, the code versions), so that what a result holds can
 * be looked up in one place.
 *
 * The server side of each shape is named in the comments: docs/api.md for the
 * routes, ue_assess/model.py for values, events, trials and measures, and
 * ue_assess/results.py for a recording's result. This file holds no code.
 */

/**
 * How far a number can be trusted. The same four words are used on every number,
 * table cell, chart point, timeline item and overlay point in the app.
 * @typedef {'measured'|'estimated'|'unreliable'|'unavailable'} Status
 */

/**
 * A number with its unit and how far to trust it (model.Value).
 * @typedef {object} Value
 * @property {number|null} value
 * @property {string} unit
 * @property {Status} status
 * @property {string[]} reasons  Full sentences; empty when simply measured.
 */

/**
 * Something that happened at the test equipment (model.Event).
 * @typedef {object} TestEvent
 * @property {string} kind        "insert", "remove", "lift", "turn", "replace" or "transfer".
 * @property {number} time        Best single estimate, seconds on the recording timeline.
 * @property {number} earliest    The event cannot have happened before this.
 * @property {number} latest      The event cannot have happened after this.
 * @property {number|null} site   Which hole, peg place or compartment, counted from 0; shown to people as site + 1.
 * @property {'confirmed'|'single'|'inferred'} confidence
 * @property {'left'|'right'|null} hand
 * @property {{seen_by?: string[], timed_by?: string, counted?: boolean, why_not_counted?: string} & Object<string, *>} evidence
 *   What the detector noted in support of the event. The app puts four entries into words: `seen_by`, the serial
 *   numbers of the cameras that saw it; `timed_by`, a phrase saying what its time was taken from; `counted`, false for
 *   an event that is listed but does not count toward the score (a block thrown over, a carry by another hand); and
 *   `why_not_counted`, a short phrase saying why such an event does not count. The others are the detector's
 *   working figures and are not shown.
 * @property {string[]} flags     Remarks on the event itself, such as "seen by one camera only"; never why it does not count.
 * @property {'auto'|'clinician'} source
 */

/**
 * The timed part of the recording (model.Trial).
 * @typedef {object} Trial
 * @property {number|null} start
 * @property {number|null} end
 * @property {[number, number]|null} start_span  Span in which the start may lie.
 * @property {[number, number]|null} end_span
 * @property {string} start_rule  What defines the start for this test.
 * @property {string} end_rule
 * @property {'auto'|'clinician'} start_source
 * @property {'auto'|'clinician'} end_source
 * @property {'completed'|'stopped early'|'recording ended'|'not found'} status
 * @property {string} progress    How far the test got, for example "7 of 9 pegs placed".
 */

/**
 * One attempt at the test found in a recording, which may hold the examiner's
 * demonstration and a practice run before the timed trial (model.TaskResult.attempts).
 * @typedef {object} Attempt
 * @property {number|null} start  Null when the start was not seen.
 * @property {number|null} end
 * @property {'completed'|'stopped early'|'recording ended'|'not found'} status
 * @property {string} progress
 * @property {'patient'|'another person'|'unknown'} by
 */

/**
 * Where the test equipment is. `display` holds what the app draws: `sites` as
 * points, every other entry as an outline; `pixels[serial]` holds the same entries
 * projected into that camera's picture ([null, null] behind the camera).
 * @typedef {object} Apparatus
 * @property {{sites?: number[][], pixels?: Object<string, Object<string, (number|null)[][]>>} & Object<string, *>} [display]
 */

/**
 * What a test detector found (model.TaskResult.to_dict plus what the pipeline adds).
 * When no test was recognized only `task: null`, `selection`, `notes`, `checks` and `review_read` are present.
 * @typedef {object} TaskResult
 * @property {'9HPT'|'BBT'|'FDT'|null} task
 * @property {Apparatus} [apparatus]
 * @property {TestEvent[]} [events]
 * @property {Trial} [trial]            The attempt that was scored.
 * @property {Attempt[]} [attempts]     Every attempt found, in time order.
 * @property {string} [outcome_label]
 * @property {Value} [outcome]
 * @property {Object<string, Value>} [counts]
 * @property {Object<string, string>} [count_labels]  The name to show for each count, by its key.
 * @property {'left'|'right'|null} [working_hand]
 * @property {number|null} [working_hand_index]
 * @property {string[]} notes           Full sentences on how the test was read, which can change the score; they
 *   count holes and peg places from 1.
 * @property {string[]} [remarks]       Full sentences on what cannot change the score, such as another attempt in the
 *   recording, or frames lost in gaps too short to move a moment of the test. The quality panel lists them without
 *   letting them lower its overall status.
 * @property {string[]} [checks]        Full sentences that ask the clinician to check something in the video. They affect
 *   the score as notes do, and the quality panel lists each as an item that `asks`. A check about a reason of a
 *   value is that reason followed by its request.
 * @property {Object<string, Array<[number, number, string]>>} [site_states]  Runs of a state per site; the keys count from 0.
 * @property {{source: 'clinician'|'detected'|'folder name'|'none', clinician: string|null, detected: string|null,
 *   folder_hint: string|null}} selection  Where the test came from: what the clinician had chosen when the
 *   analysis ran, what the software recognized, what the folder is called, and which of them was taken.
 *   What the software recognized is found here only.
 * @property {{task: string|null, hand: string|null, trial_start_s: number|null, trial_end_s: number|null,
 *   penalties: Object<string, number>|null}} review_read  The entries of the review the test was read with.
 */

/**
 * One movement measure (model.Measure.to_dict).
 * @typedef {object} Measure
 * @property {string} key
 * @property {string} label
 * @property {string} group
 * @property {Value} value
 * @property {string} definition
 * @property {number|null} n               How many movements or cycles the value summarizes.
 * @property {[number, number]|null} spread  Interquartile range where the value is a median.
 * @property {boolean} headline
 * @property {'wrist'|'center of the palm'|null} point  The point of the hand the value was taken from; null for
 *   a value not taken from its path. Values taken from different points are not compared.
 * @property {string} detail  A fact of this recording that the value is based on, as a sentence (the hand's length,
 *   for the opening relative to it); '' when there is none. Shown beside the definition.
 */

/**
 * One camera of a recording (results.assemble).
 * @typedef {object} CameraInfo
 * @property {string} serial
 * @property {string|null} name    The name Settings gives the camera, null without one; added by the server when it
 *   sends the result, which then calls the camera by it in every sentence ("camera A").
 * @property {number} fps            Rate the camera recorded at.
 * @property {number} frames         Distinct color pictures it recorded.
 * @property {number} width
 * @property {number} height
 * @property {string|null} video     File name of the preview video, null when there is none.
 * @property {number|null} video_fps  Nominal rate of the video file.
 * @property {number[]} video_times  When every picture in the video was taken, in seconds on the clock all cameras share.
 * @property {boolean} used_for_3d   False for a camera that could not be related to the reference camera.
 * @property {[number, number, number]|null} position  The camera's position in meters, in the table frame; null when it
 *   is not used for 3D, because its place in that frame is not known.
 * @property {string[]} issues       Remarks on what this camera recorded, as phrases, such as image files that are
 *   missing, time stamps out of order, and images that were present but could not be read; once the timed part is
 *   known, problems with the color images and gaps in the video are reported only where they fall inside it. The quality
 *   panel repeats each of them. Frames the camera dropped are reported by the test's notes and remarks instead.
 */

/**
 * How the cameras were related to each other (results.assemble, from geometry.calibrate).
 * @typedef {object} Calibration
 * @property {'good'|'fair'|'single'} grade
 * @property {string} reference      Serial number of the camera whose table frame is the world frame and whose clock
 *   the timeline follows: the one chosen in Settings, or the camera kept alone when the two could not be related.
 * @property {Object<string, Object<string, *>>} reports  Per camera, the calibration's working figures; a figure
 *   that could not be computed is null.
 * @property {string[]} unlinked     Cameras graded poor and left out of 3D.
 * @property {Object<string, boolean|null>} table_confirmed  Per camera: whether the surface taken for the table
 *   is one the hand worked on; null when that could not be determined.
 */

/**
 * One hand followed through the recording.
 * @typedef {object} HandInfo
 * @property {number} index
 * @property {'left'|'right'|'unknown'} side
 * @property {boolean} tested
 * @property {number} seconds_in_view
 * @property {Object<string, *>} side_evidence  How the side was decided: the software's working figures, not shown.
 * @property {Array<[number, number, string]>} tracking  Runs of "two cameras", "one camera",
 *   "interpolated", "uncertain" or "not tracked".
 */

/**
 * A plain array stored as a binary file next to the result.
 * @typedef {object} SeriesInfo
 * @property {string} file
 * @property {number[]} shape
 * @property {string} dtype  The type of each number, as numpy names it ("float32", "uint8").
 * @property {number} [t0]  Time of the first sample (hand positions only).
 * @property {number} [dt]  Seconds between samples.
 */

/**
 * What the clinician entered for a recording (the body of PUT .../review).
 * @typedef {object} Review
 * @property {'9HPT'|'BBT'|'FDT'|null} task
 * @property {'left'|'right'|null} hand
 * @property {number|null} trial_start_s
 * @property {number|null} trial_end_s
 * @property {{supination: number, board_touch: number, drop: number}|null} penalties
 *   Functional Dexterity Test: how often each penalized thing happened. Null until the
 *   clinician has entered them; all zeros states that none occurred.
 * @property {{value: number, unit: string, method: string}|null} clinician_score
 * @property {boolean} excluded
 * @property {string} note
 * @property {Array<{t: number, label: string, t_end?: number, kind?: string}>} marks  With `t_end` a mark is a span.
 *   `kind` is the clinician's own short tag. Each is left out where there is none.
 * @property {string} reviewer
 * @property {string} [timeline_camera]  As stored, not sent: the camera whose clock the times above follow, the
 *   reference camera of the result on screen when they were set.
 */

/**
 * State of one analysis step.
 * @typedef {object} Step
 * @property {'done'|'failed'|'running'|'outdated'|'waiting'} state
 * @property {string} [message]
 * @property {string} [technical]  For a failed step: the technical error, for the hover help.
 * @property {number} [progress]
 */

/**
 * GET /api/recordings/{patient}/{recording}. Before the first analysis only
 * `recording`, `review`, `state`, `steps`, `older_than_review` and `older_than_settings` are present.
 * @typedef {object} RecordingResult
 * @property {{id: string, patient: string, name: string, started_at: string|null, duration_s: number|null,
 *   path_hint: string, task_hint: string|null, cameras?: string[], issues?: string[],
 *   left_out?: Array<{serial: string, name: string|null, why: string}>}} recording
 *   `left_out`: cameras recorded but left out of the analysis, with why; the result's `cameras` are those used.
 * @property {'ready'|'waiting'|'running'|'failed'|'outdated'} state
 * @property {Object<string, Step>} steps
 * @property {Partial<Review>} review  The review as it is stored now, which may be newer than the result.
 * @property {boolean} older_than_review  The result was computed before the latest change to the test, hand, trial
 *   times or penalties of the review; comparisons and notes refuse it until the test is read again. False without a result.
 * @property {boolean} older_than_settings  The calibration was made for a different reference camera from the one
 *   Settings names now; the state is then 'outdated'.
 * @property {number} [schema]  Version of the layout of a stored result.
 * @property {Object<string, number|null>} [versions]  By step, the version of the code it ran with.
 * @property {CameraInfo[]} [cameras]
 * @property {Calibration} [calibration]
 * @property {HandInfo[]} [hands]
 * @property {{index: number|null, side: string|null, source: 'clinician'|'detected', detected_side: string|null}} [tested_hand]
 *   `detected_side` is what the software took the hand for, kept when the clinician said otherwise.
 * @property {TaskResult|null} [task]
 * @property {Measure[]} [measures]
 * @property {{file?: string, shape?: number[], dtype?: string, t0?: number, dt?: number, samples?: number,
 *   series?: Array<{key: string, label: string, unit: string, group: string, definition: string, status: Status, reasons: string[]}>,
 *   speed?: {t0: number, dt: number, values: (number|null)[]}, units?: Array<[number, number]>}} [curves]
 *   `series` describes the columns of the binary file `file`, which has one row every `dt` seconds from `t0`.
 *   `units` are the movements the measures were taken from, each as its start and end in seconds. `speed` is the
 *   wrist's speed as a list; an older result holds it alone.
 * @property {Array<{n: number, kind: string, t0: number|null, t1: number, earliest: number, latest: number,
 *   site: number|null, uncertain: boolean}>} [cycles]  One per event that counts in the score, numbered among the
 *   events of its kind. It runs from the counted event before it (`t0`, null when not known) to its own event (`t1`).
 * @property {Array<{t0: number, t1: number, kind: 'movement'|'handling'}>} [phases]  When the hand was moving and
 *   when it was handling something.
 * @property {{joints: Array<{key: string, label: string, definition: string, unit: string, min: number|null,
 *   max: number|null, range: number|null, typical: number|null, n: number, status: Status, reasons: string[],
 *   series: string}>, notes: string[]}} [rom]  The range of motion of each joint. `series` is the key of the joint's
 *   curve in `curves.series`.
 * @property {{skeleton?: SeriesInfo, skeleton_quality?: SeriesInfo, overlay?: Object<string, SeriesInfo>}} [series]
 * @property {{overall: Status, items: Array<{key: string, label: string, status: Status, text: string, affects_score: boolean,
 *   asks: boolean}>}} [quality]
 *   `overall` is never better than the score's own status; items may share a label. `asks`: the text asks the clinician
 *   to do something; false once the review answers it (the hand or the test chosen), and the text is then the facts it
 *   states, without the request.
 * @property {number} [uncertain_mm]  A joint with a larger estimated error is drawn as uncertain.
 */

/**
 * One row of a patient's recording list (GET /api/patients/{patient}).
 * @typedef {object} RecordingRow
 * @property {string} id
 * @property {string} name
 * @property {string|null} started_at
 * @property {number|null} duration_s
 * @property {string} path_hint
 * @property {number} cameras  How many cameras recorded it.
 * @property {'ready'|'waiting'|'running'|'failed'|'outdated'} state
 * @property {Object<string, Step>} steps
 * @property {string|null} task
 * @property {string|null} task_hint
 * @property {'clinician'|'detected'|'folder name'|'none'} task_source
 * @property {string|null} hand
 * @property {'clinician'|'detected'|null} hand_source  Null until the recording has been analyzed.
 * @property {string|null} trial_status
 * @property {(Value & {label: string})|null} outcome
 * @property {Status|null} quality  Overall status of the checks, never better than the score's own; null until the recording has been analyzed.
 * @property {boolean} older_than_review  As for the recording itself (RecordingResult): its result was computed before
 *   the latest change to the test, hand, trial times or penalties. False without a result.
 * @property {boolean} older_than_settings  As for the recording itself (RecordingResult).
 * @property {number} attempt
 * @property {boolean} excluded
 * @property {string} note
 */

/**
 * One row of the patient list (GET /api/patients).
 * @typedef {object} PatientRow
 * @property {string} id
 * @property {number} recordings
 * @property {string|null} first
 * @property {string|null} last
 * @property {Object<string, number>} tests  How many recordings of each test, by the test their folders name.
 * @property {number} waiting  Recordings whose analysis is not complete or is out of date.
 * @property {number} running
 * @property {number} failed
 */

/**
 * GET /api/jobs.
 * @typedef {object} Jobs
 * @property {{patient: string, recording: string, step: string, progress: number}|null} running
 *   `step` is the analysis step under way, '' for an instant before the first one is named; `progress` stays 0 for a step that does not report it.
 * @property {Array<{patient: string, recording: string}>} queued
 * @property {Array<{patient: string, recording: string, ok: boolean, message: string, technical?: string}>} recent
 *   The analyses that ended last, newest first. `technical` is the technical error of one that stopped outside its steps.
 */

/**
 * One row of a comparison: the score, a count or a movement measure, one value per recording.
 * @typedef {object} CompareRow
 * @property {string} key          "score", "clinician_score" (the clinician's own score, right after the score,
 *   present when any recording has one), "count.<key>" or a measure's key.
 * @property {string} label
 * @property {string} unit
 * @property {string} group
 * @property {boolean} headline    The score, the clinician's own score, the Functional Dexterity Test's total
 *   with penalties and the headline measures.
 * @property {'lower'|'higher'|null} better  Set on the same three score rows only.
 * @property {boolean} diagnostic  A count that describes the recording or the evidence, not the patient.
 * @property {string} [definition]  Measure rows only.
 * @property {string[]} [details]   Measure rows only: per recording, the fact of that recording the value is based on
 *   (Measure.detail), '' where there is none.
 * @property {Array<'wrist'|'center of the palm'|null>} [points]  Movement-measure rows only: the point of the
 *   hand each value was taken from. A value taken from a different point than the value at `base` has no change.
 * @property {(Value|null)[]} values  Null where a recording has no such value.
 * @property {number|null} base    Index of the value the others are compared with: the first usable value of a
 *   recording that is not left out of comparisons. Null when there is none.
 * @property {({absolute: number, percent: number|null}|null)[]} change  Null at `base` and wherever a value is
 *   not compared.
 */

/**
 * One group of POST /api/compare: recordings of the same test and hand, scored the same way.
 * @typedef {object} CompareGroup
 * @property {string} task
 * @property {string|null} hand
 * @property {string|null} outcome_label  The score's name. Blocks counted over another length of time are
 *   another score, so one test and hand can have several groups.
 * @property {Array<{id: string, name: string, started_at: string|null, quality: Status, trial_status: string,
 *   excluded: boolean, clinician_score: {value: number, unit: string, method: string}|null}>} recordings
 * @property {CompareRow[]} rows  The score first.
 * @property {string} measurement_error_note
 */

/**
 * GET and PUT /api/settings (ue_assess.config.Settings).
 * @typedef {object} Settings
 * @property {string[]} data_folders
 * @property {string} library_folder
 * @property {string} models_folder
 * @property {number} frame_stride
 * @property {boolean} use_second_hand_model
 * @property {string} reference_camera  Serial number of the camera the analysis measures from; '' for the camera of
 *   each recording whose serial number comes first.
 * @property {Object<string, string>} camera_names  Optional short names by serial number, shown in place of it.
 * @property {number} marker_check_line_mm  What the 100 mm line of the printed marker board really measures.
 * @property {number} bbt_seconds       How long the Box and Blocks Test runs.
 * @property {number} fdt_time_limit_s  After how long a Functional Dexterity Test is stopped.
 * @property {string} reviewer          Name of the clinician; stored with the corrections and notes they save.
 * @property {string} ollama_url
 * @property {string} ollama_model
 */

/**
 * GET /api/system.
 * @typedef {object} System
 * @property {string} version
 * @property {string[]} tests
 * @property {string[]} cameras  Serial numbers of every camera found in the recordings, sorted.
 * @property {string[]} settings_notes  What the user should know about how the settings file was read, such as an
 *   earlier version's file that labeled two cameras as the front camera.
 * @property {string[]} models_missing
 * @property {Array<{path: string, exists: boolean}>} data_folders
 * @property {{path: string, writable: boolean}} library
 * @property {{configured: string, reachable: boolean, available: string[], note?: string}} language_model
 * @property {boolean} can_quit  The installed app runs the server, and the app's Quit button stops it.
 */

/**
 * GET /api/models, and the answer to fetching or copying them.
 * @typedef {object} Models
 * @property {string} folder     The models folder of the settings.
 * @property {string[]} missing  Files the hand models in use still need.
 * @property {Array<{name: string, megabytes: number, terms: string, present: boolean}>} files
 * @property {{state: 'idle'|'running'|'done'|'failed', fraction: number, file: string|null, index: number, count: number,
 *   problems: string[]}} download  The download started from the set-up page; `problems` has a sentence for each file that failed.
 */

export {};
