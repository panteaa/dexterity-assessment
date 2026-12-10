# Troubleshooting and limits

## When something does not work

| what you see | what to do |
|---|---|
| **No data folder has been chosen yet** | Press **Open Settings** and add the folder that holds the patient folders ([first analysis](first-analysis.md#2-tell-the-app-where-things-are)). |
| **The data folder was not found**, or "... cannot be reached" | The drive with the recordings is not connected. Plug it in and press **Rescan** on the patient list. |
| **No patients were found** | The data folder holds no patient folders. Point Settings at the folder *above* the patient folders ([folder layout](recording.md#where-the-files-go)). |
| **No recordings were found for this patient** | Each recording must be a folder with one sub-folder per camera, holding that camera's pictures ([folder layout](recording.md#where-the-files-go)). |
| A new recording does not appear | Press **Rescan** on the patient list. |
| **Not saved.** followed by a reason, on the Settings page | Nothing was saved. Correct what the reason names. For example, the results folder cannot be the data folder or inside it, and every folder must be a full path. |
| Settings: **missing from the saved folder: ...** | The hand model files are not where Settings says. See [Install and start the app](install.md). |
| A recording says **... failed:** with a reason | Read the reason, then press **Try again**. If it fails again, the recording itself may be incomplete (a camera folder missing, a copy cut short). Rest the pointer on the reason to read the technical detail; the installed app also writes it to its log. |
| **... failed: The worker processes of the analysis could not start** | The computer could not run the analysis's helper programs, mostly for lack of memory. Close other programs and press **Try again**; if it happens again, quit the app and open it again. |
| **... failed: There is no room left on the disk** | The drive with the results folder is full. Free some space on it, then press **Try again**. |
| **... failed: A file of the recording or of its results could not be read or written** | The drive was disconnected, or the folder cannot be opened. Connect it, check that the folder opens, then press **Try again**. |
| **... failed: The hand model files could not be loaded** | Fetch or copy the model files again on the Set up page ([Install and start the app](install.md)). |
| **Out of date** / **Analyze again** | The results were made by an earlier version of the software, or with a different reference camera than the one now chosen in Settings (the recording's page says which). Press **Analyze again**. |
| **Computed before the latest corrections** / **Read the test again** | Press **Read the test again** to bring the result up to date with your corrections. |
| A test rule was changed in Settings | Open each recording analyzed earlier and use **Read the test again** under its score. |
| A banner asks about **Cameras** or **Table** | Check that both cameras see the hand, the apparatus and a bare part of the table top ([Set up the cameras and the table](camera-setup.md#what-helps-the-analysis)). The optional printed marker board can help relate the cameras. |
| The wrong test or hand | Choose the right one at the top of the recording ([correcting](reading-results.md#5-correct-the-test-the-hand-the-start-and-the-end)). |
| A recording cannot be checked on the patient's page | Only a recording whose analysis is complete and up to date can be put in scope for Compare, Report and Chat. Analyze it first. |
| **No recording is in scope** | Check one or more analyzed recordings on the **Recordings** tab, or click scores on the **Overview** tab. |
| **The recordings could not be compared** or **The report could not be written** | The sentence under it names the recording that is blocking it (being analyzed, or computed before your latest correction) and what to do. |
| Trends says **One recording in scope** | A trend needs two or more recordings of the same test and hand. Put more in scope. |
| The **Assistant** button shows no panel at the right | In a narrow window the report and the chat are tabs beside **Annotations**. Make the window wider for the panel. |
| The page does not fit, or the text is too small | **A A A** at the top right sets the text size. In a small window the recording page scrolls as a whole. |
| The curves or the events list of the Timeline tab are not in view | Scroll inside the tab; only the tab's own area scrolls. |
| **This recording has no range-of-motion results** | It was analyzed by an earlier version. Analyze it again. |
| A wrist angle is **not available** | The forearm was not seen well enough behind the wrist (out of the picture, too short, a loose sleeve); the reason says which. See [Range of motion](how-it-works.md#range-of-motion). |
| **Use the local language model** is not offered on a report | No model is chosen in Settings, or its program is not running. The report is complete without it ([the report and the chat](assistant.md#setting-up-the-optional-language-model)). |
| Chat: **No language model is chosen, so answers list the matching facts only** | This is the chat without a model. To use one, choose it in Settings. |
| Report: **Checked: 1 sentence removed** | The language model wrote a sentence that nothing in the findings supports, such as a plan item for a measure whose status is "measured". The sentence was taken out; the rest is the model's text. |
| Report: **Check: wording replaced** | The language model's text failed the check and was not used; the closing part is the software's own wording. |
| Chat: **Not answered** | The question asked for a diagnosis, a cause, a prognosis, advice on treatment or a judgment against what is normal, asked about other patients, or read as an instruction. Ask about what was measured. |
| **Copy** says the browser did not allow copying | Use **Download**, or **Print**. |

The app writes nothing into the data folder, and a new analysis never overwrites
what you entered: your corrections, notes, marks, edited reports and the chat's
conversation are kept apart from the automatic results.

## What the software cannot do

- **It is research software, not a medical device.** Every result must be checked by
  a clinician against the recording.
- **It does not record.** Recordings come from a separate program
  ([Record a session](recording.md)).
- **It measures the hand only.** Nothing is measured about the trunk or the
  shoulders.
- **It does not detect penalties** in the Functional Dexterity Test. It marks
  moments worth checking (the palm turned up, another hand at the board, a peg put
  back unturned); you enter the penalties.
- **It cannot always tell who did the test.** Hands are told apart by size where
  both cameras measured them. An adult's hand cannot be told apart from an older child's,
  and with one camera any hand of the same side that reaches in while the patient's
  hand is away can be taken for the patient's. Where it is unsure, the app asks.
- **Some moments are hidden.** A peg held in a hole looks like fingers lying over an
  open hole; an empty hand over the Box and Blocks partition looks like one carrying
  a block; thin pegs may not show in the depth image. Such events are flagged.
- **There are no norms.** No reference values for the movement measures or the joint
  angles exist for the patients this app is meant for, so none are shown, and no change in
  a movement measure or an angle is called better or worse.
- **The joint angles are not goniometer measurements.** They are worked out from the
  hand found in the pictures; expect errors of several degrees. The wrist's two
  angles are estimates that can be off by ten degrees or more, and their size has
  not been checked against a goniometer. They show the motion used in the test, not
  the most a joint can do ([Range of motion](how-it-works.md#range-of-motion)).
- **The report and the chat can be wrong.** Their numbers are checked against the
  results, but a sentence built from the right numbers can still say something the
  results do not support, and an answer can miss the point of the question. They give no
  diagnosis, prognosis or advice on treatment
  ([The report and the chat](assistant.md)).
- **How repeatable the measures are is not known yet.** They were developed on
  recordings of one healthy adult and on simulated movements. Read small changes
  between recordings with caution.

The details per test are in [How each test is read](tests.md); per measure in
[Movement measures](measures.md).
