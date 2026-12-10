# Read and correct a result

Open a recording by clicking its time on the patient's page. Everything about one
recording is on one screen. The pictures show DEMO_01, a demonstration session of an
adult, and for the pages that need several visits a made-up patient ("V1") whose
recordings are a second or two long.

## 1. Find your way around

![A recording's page, with numbered parts](images/recording-overview.png)

1. **Test** and **Hand**, as the software recognized them (marked **(automatic)**),
   and **Trust**: how far the recording can be trusted overall. The arrows go to the
   patient's earlier and later recordings.
2. **The videos** of the two cameras, with the tracked hand and the test equipment
   drawn on them. **+** and **−** zoom, and dragging moves the picture.
3. **The score**, with its status, and the test's counts next to it.
4. **3D view**: the hand over the table. Choose the side to look from, or make
   it **Larger**. It is the small picture under the score. Where there is room next
   to the videos, as on the Timeline tab, it stands beside them at their height.
5. **Playback**: **Play**, one frame or one second back and forward, and the speed
   (0.25×, 0.5×, 1×, 2×). **Mark** notes the moment, **View** chooses what is drawn
   on the videos, and **Key** explains the drawings and lists the keyboard shortcuts.
6. **The strip**: the whole recording at a glance, with the timed trial, each event,
   how the hand was tracked, your marks and the playhead. Click it to go to a moment.
7. **The tabs**: **Overview**, **Timeline**, **Measures**, **Range of motion** and
   **Annotations**. Only the tab's own area scrolls. Drag the short line between the
   strip and the tabs up or down to give the tabs or the videos more height; the app
   remembers it, and a double-click sets it back.
8. **Assistant** opens a panel at the right with a written **Report** and a **Chat**
   about this recording ([The report and the chat](assistant.md)). In a narrow
   window the two are tabs beside the others.

**Explanations are in the hover help.** Rest the pointer on a measure, a value, a
status, a tab or a button to read what it is. With the keyboard, move to it with Tab;
on a touch screen, tap it. Esc closes it.

**A A A** at the top right of every page sets the text size.

| key | what it does |
|---|---|
| Space | play or pause |
| ← → | one frame back or forward |
| Shift with ← → | one second back or forward |
| `[` `]` | start and end of the timed trial at the playhead |
| M | mark this moment |
| 1 to 9, Z | in keyboard marking: mark with a kind, remove the last mark |

## 2. Read the score and its status

![The score card of a Box and Blocks recording, with the reasons in the hover help of the score](images/score-card.png)

Every number in the app carries one of four statuses:

| shown as | status | meaning |
|---|---|---|
| 47 blocks | **measured** | seen directly in the recording |
| ≈ 47 blocks estimated | **estimated** | worked out with an assumption, which the reasons name |
| ! 41 blocks unreliable | **unreliable** | computed on weak evidence; check it against the video |
| — not available | **not available** | could not be worked out; the reason says why |

1. Rest the pointer on a value to read its reasons. Selecting it (a click) opens
   them all. The key at the bottom of every page repeats the four statuses.
2. Rest the pointer on the name of the score (here "Blocks in 60 s") to read
   which moments start and end the timed trial.
3. Open the **Overview** tab for **How far to trust this recording**: the checks
   behind **Trust**, starting with those that affect the score.

In the example, the 47 blocks are an estimate for two reasons: the spoken "go" is
not in the recording, so the start is taken from the first reach for the blocks;
and for 2 carries the hand was seen crossing but no block was seen to arrive.

**Read the test again**, under the score, repeats the reading of the test. Use it
after changing the test rules in Settings.

## 3. Answer what the page asks you to check

When the software needs a person to look, a banner appears under the top line of the
page. Each starts with the label of what it is about:

| banner | what to do |
|---|---|
| **Test** | The folder name and the video disagree, or the software asks you to look at a moment in the video. Choose the right test under **Test**, or check the moment. |
| **Left or right** | Choose the hand under **Hand**. |
| **Other hands** | Another hand made events in the timed part. Watch the video and decide whether someone helped with the test. |
| **Cameras** | The two cameras could not be related in this recording, so the analysis used one camera alone; the banner names it. Check that both cameras see the whole working area ([camera setup](camera-setup.md#what-helps-the-analysis)). |
| **Table** | The surface taken for the table may be a wall or the floor. Check that the cameras see the table top. |

A banner that asks for a choice (the test, the hand) disappears as soon as you make
the choice.

## 4. Follow the test on the timeline

The **Timeline** tab draws everything against time.

![The Timeline tab: curve choices, the rows that can be shown, the timed trial with its handles, events and numbered cycles](images/recording-timeline.png)

1. **Curves.** Choose what to draw against time in the first list, and **Add a
   second curve** in the second. The second curve is read against its own axis at
   the right.
2. **Rows.** The buttons show or hide each kind of event. **Rows** opens the
   other choices: the **Cycles** (one per counted peg or block, numbered as the
   score counts them), **Moving and handling** (a shade behind the curves: plain
   while the hand moved, hatched while it handled something) and a thin row for
   each hole or compartment.
3. **Zoom.** **+** and **−** zoom in and out on the playhead; Ctrl or Cmd with the
   mouse wheel zooms where the pointer is. **Whole recording** zooms back out. You can
   also drag along the strip above the tabs to choose the part shown.
4. **Timed trial.** The bar is the part of the recording the score is taken from,
   with a handle at each end.
5. **Events and cycles.** Each event has a mark at its best estimate, on a bar that
   shows when it could have happened. A dashed cycle with "?" may have its number
   in the wrong place. Click an event to go to it and read about it.

While the Timeline tab is open the videos are smaller and the 3D view stands beside
them, so that the rows of events, a curve and the line under the timeline are in view
together. Scroll down in the tab for the list of all events.

![Two curves on the timeline, the wrist's speed and the thumb-to-index opening, with the values under the pointer](images/recording-curves.png)

Rest the pointer on a curve to read the time and the values there; near the bottom
of the tab the readout appears above the pointer. A curve is drawn
plain where it is measured, dashed where it is estimated and gray where it is
unreliable; where it has no value the line stops. Any of the measured quantities
can be drawn: speeds of the wrist and of each fingertip, acceleration, height above
the table, hand opening, and each joint angle.

## 5. Correct the test, the hand, the start and the end

What you set replaces what the software found. It is saved at once, and the
software reads the test again with it. This took from half a minute to a minute
and a half on the demonstration recordings.

- **Test** or **Hand**: choose from the list at the top. The entry marked
  **(automatic)** is what the software found; choosing it again goes back to that.
  After your own choice, **set by you** shows beside the list. When a banner asks
  you to confirm the test or the hand, the software's pick is also in the list with
  **(confirm)**: choose it if it is right.
- **Start and end of the timed trial**: on the Timeline tab or on the strip, drag
  the handle at either end of the timed trial. Or move the playhead to the right
  moment and press **Trial starts here** or **Trial ends here** under the timeline
  (keys `[` and `]`).

  The line under the timeline says what is set, for example "Timed trial: 3.00 s to
  25.52 s, start set by you, end found by the software." **Automatic start** and
  **Automatic end** undo your change.

While the test is read again, a banner says so and the old results stay in view:

![The banner shown while the analysis is updated after a correction](images/correction-updating.png)

When it is done, the score and the timeline follow the new start and end. For the
Box and Blocks Test, an end that makes the trial longer or shorter than 60 seconds
renames the score (for example "Blocks in 45 s"), and it is then compared only with
counts over the same time.

### Other entries

- **Several attempts in one recording**: the score card lists them. Press **Score
  this one** next to the attempt that is the real test.
- **Your own score**: open **Enter your own score** under the score and type your
  stopwatch time or your count. It is shown and compared next to the software's
  score and does not replace it.
- **Penalties (Functional Dexterity Test)**: open **Enter penalties and your own
  score** and type how many times you saw each, or press **None occurred**.
  **Take the entry back** removes it. The software does not detect penalties.

## 6. Look at the measures and the range of motion

The **Overview** tab shows the main measures of the test. The **Measures** tab lists
all of them by group (Timing, Movement, Hand opening, Tracking); **Find a measure**
narrows the list. Rest the pointer on a name to read its definition, and on a value
to read why it is estimated or unreliable. Each measure is described in [Movement
measures](measures.md).

![The Measures tab: every measure of the recording by group, with its value and status](images/recording-measures.png)

![The Range of motion tab: lowest, highest, range and typical angle of each joint, with a small curve](images/recording-rom.png)

The **Range of motion** tab shows, for each joint of the tested hand, the lowest and
the highest angle it reached in the timed part, the range between them and the
typical angle, all on one scale.

1. Rest the pointer on a joint to read how its angle is defined.
2. Press **Plot**, or the small curve itself, to draw the angle on the timeline.
3. Read **About these angles** once. In short:
   - The angles are worked out from the hand found in the pictures. They are not
     goniometer measurements; expect errors of several degrees.
   - The two wrist angles are estimates that can be off by ten degrees or more.
   - The range is the motion the hand used in this test, not the most the joint
     can do.
   - Use them to follow one patient from recording to recording.

With the Assistant open next to it, the table has less room. It then leaves out the
**Typical** column (the dark line on the bar is the typical angle; rest the pointer
on the bar to read it) and shows each status as its mark only.

More: [Range of motion](how-it-works.md#range-of-motion).

## 7. Mark moments and write your note

![The Annotations tab: marks with a kind and a few words, the keys of keyboard marking, export, and the clinician's note](images/recording-annotations.png)

On the **Annotations** tab:

1. **Mark this moment** adds a mark at the playhead. **Start a span**, then **End
   the span** with the playhead later in the recording, marks a stretch of time. From anywhere
   on the page, **Mark** or the key M asks for a few words first.
2. Give a mark a **Kind** and a few words in its row. Click its time to go there.
   **Delete** removes it.
3. **Keyboard marking**: switch it on, and each number key marks the playhead with
   its kind (Drop, Compensation, Tremor, Rest, Other), even while the recording
   plays. Z removes the last mark. **Edit keys** changes what each key marks.
4. **Export marks and events** downloads your marks together with the software's
   events as a **JSON** or **CSV** file.
5. Type your **note** for the recording in the box at the right. It is saved when
   you leave the box.
6. **Leave this recording out of comparisons** takes it out of the patient's charts,
   comparisons and reports, for example when it was interrupted.

Marks show on the strip and on the timeline, and marks and note are included in the
report.

## 8. Look across visits on the patient's page

Click the patient's name at the top to go back to the patient's page. It has six
tabs that all work on the same **scope**: the recordings you chose.

![A patient's page with four recordings checked](images/patient-recordings.png)

1. Check the recordings you want to look at. The box in the heading checks every
   recording shown; **Test**, **Hand** and **Order** narrow and sort the list.
2. The **Scope** line says what is chosen. **Clear** empties the choice; with
   nothing chosen, the tabs show the recordings of the test and hand recorded last
   ("most recent").
3. The tabs **Overview**, **Trends**, **Compare**, **Report** and **Chat** show the
   recordings in scope.
4. **Compare selected** and **Write report** open those tabs.

Only a recording whose analysis is complete and up to date can be chosen.

**Overview** has one row per test and hand and one column per visit day. Click a
score to put its recording in scope or take it out; double-click to open the
recording.

![The Overview tab: scores by test, hand and visit day](images/patient-overview.png)

**Trends** shows the score and the measures you choose over the recordings in scope,
with the change since the first and since the previous recording. **Measures**
chooses which are shown. Point at a dot to read its value.

![The Trends tab: the score and three joint ranges over four visits](images/patient-trends.png)

**Compare** puts the recordings side by side, measure by measure.

![The Compare tab for four recordings of one test and hand](images/patient-compare.png)

With many recordings in scope the table is drawn more compactly, so that the small
chart at the end of each row stays in view. A value then shows its mark without the
status word; the word is in the hover help.

Only recordings of the same test, done with the same hand and scored the same way,
are compared, in the order they were made. A scope that mixes tests or hands is
split, one table per test and hand. Each change is counted from the **starting
point**, the earliest recording with a usable value, and is shown in the measure's
unit and in percent.

Only the test score has an agreed direction, and the page says which ("A lower value
is the better performance."). Movement measures and joint angles are compared
without calling a change better or worse: whether a faster or straighter movement is
progress depends on the child and on the goal. Values that are unreliable or not
available are not compared. Under each table, a note says what is known about the
measurement error of the test's score in children with cerebral palsy.

## 9. Write the report, or ask a question

The **Report** tab writes a report about the recordings in scope, in one of four
formats, which you can edit, copy, download or print. The **Chat** tab answers
questions about them from their results. Both are also in the **Assistant** panel
of a recording. [The report and the chat](assistant.md) explains how they work,
what an optional language model on this computer adds, and their limits.

Next: [Troubleshooting and limits](troubleshooting.md).
