# The web app

Plain HTML, CSS and JavaScript modules, served as static files by
`python -m ue_assess serve` together with the API in `docs/api.md`. There is no
build step and no third-party code: the browser runs exactly what is in this
folder. Nothing is fetched from another computer.

The app works only when the server serves it, at the address the server prints. Its
requests go to `/api/...` on the page's own address. The server refuses requests
from any other page, including one on another port of this computer, and refuses
to be shown inside another page, so there is no separate development server.

## Where things are

    index.html               the frame of every page: bar at the top, key at the bottom
    app.css                  the stylesheet of the frame, the shared parts and the recording page; colors, the
                             spacing steps and the type sizes are custom properties at its top
    css/                     the stylesheets of the patient's page and of the Assistant
    js/
      main.js                start-up: shows the view that belongs to the address
      router.js              the addresses of the views (hash routes)
      api.js                 every call to the server, and the order of saves and reads
      store.js               what the browser remembers: display preferences
      jobs.js                watches the analysis queue while anything is running
      types.js               shapes of the server's data (JSDoc, no code)
      dom.js                 building elements from text, never from markup; tabs and popovers
      tip.js                 hover help: one box for the whole app
      format.js              dates, numbers and the server's codes in plain words
      trust.js               how measured, estimated, unreliable and unavailable are shown
      canvas.js, chart.js    drawing helpers; the score-over-time chart and the row charts
      hand.js                drawing a tracked hand, the same on the videos and in 3D
      assistant/             the report and the chat, mounted by the patient's page and the recording page
      patient/               the parts of the patient's page
      views/                 one module per view
        patients.js          #/
        patient.js           #/patient/<id>
        recording.js         #/patient/<id>/recording/<recording>, with ?tab=, ?t=<seconds>, ?measure=<key>
        compare.js           the Compare tab of the patient's page; the earlier address
                             #/patient/<id>/compare?ids=a,b leads to it
        note.js              the earlier address #/patient/<id>/note?ids=a,b, which leads to the Report tab
        settings.js          #/settings
        setup.js             #/setup: the hand model files (download, or copy from a folder) and what else is needed
      recording/             the parts of the recording view
        model.js             the result plus the per-frame binary files
        review.js            what the clinician entered, and saving it
        playback.js          one clock for both videos
        stage.js             the videos with their overlays, sized to the space available, and the 3D view
        scene3d.js           the 3D view
        timeline.js          the strip under the videos and the Timeline tab
        curves.js            drawing a quantity against time
        scorecard.js         score, attempts, counts, the clinician's own score
        measures.js          the tiles, the Measures tab and the Range of motion tab
        panels.js            the checks, and the requests at the top of the page
        annotations.js       marks, keyboard marking, the note, export
        sheet.js             the recording as it prints

## Conventions

- A view is a module with `mount(container, route, context)`. It may return a
  cleanup function, called when the user leaves. `context.signal` is aborted at
  that moment; every request the view makes carries it, so an answer that arrives
  late is dropped.
- The page is built with `h()` from `dom.js`, which sets text and attributes only.
  Data never passes through `innerHTML`.
- Every number is shown with its status through `valueNode()` in `trust.js`. A
  canvas that draws a value uses `drawStatusPoint()` from the same file.
- Help is hover help. Anything that explains something on the page (what a
  measure is, how an angle is defined, what a button does, why a value is
  estimated) is the hover help of that thing: `tip(node, content)` from `tip.js`,
  or `term(text, content)` for a word with a dotted underline. The same box
  appears immediately on keyboard focus and on a tap, and Esc closes it. No page
  has a "What this is" section to open. A view may keep one "Key" popover
  (`popover()` in `dom.js`) for the legend of its drawings and its keyboard
  shortcuts.
- A value does not print its reasons. Its hover help shows the status and the
  first reasons, and selecting the value opens all of them. An unreliable or
  unavailable value shows its first reason on one line. In a dense table
  (`compact`) there is only the hover help. The printed sheet of a recording
  prints the score's reasons in full. Other long text in a cell of a list (a note,
  why an analysis failed) goes through `oneLine()` in `dom.js`, so a row stays a
  few lines tall whatever the server sends. In a comparison, a reason shared by
  every value of a row is shown once, under the row's name, and left out of the
  cells.
- A page states the exceptions and says nothing about the usual case: a completed
  test, a patient with nothing left to analyze, a test the software recognized by
  itself. Who made an attempt is stated only when it was another person (the
  examiner demonstrating, for example). A choice is offered only when there is
  something to choose: a filter needs two tests or two hands, the order of days
  needs two days, hiding a kind of event needs two kinds, and "the whole picture"
  needs a zoomed-in video.
- A recording whose analysis is not complete and up to date shows the state of the
  analysis in place of its score, with the button that continues it.
- The recording page is a dashboard on one screen. In a window at least 1100 px
  wide and 620 px high, only the pane of the selected tab scrolls: the header
  (date, neighbors, test, hand, the "Trust" chip) and the top band stay in view.
  The same condition is in `app.css` and in `stage.js` (`ONE_SCREEN`). In a
  narrower window the same parts are stacked and the page scrolls.
- The videos are the core of the top band and get the most room. Its left column
  is the player: the camera videos side by side, as wide as the column, with the
  transport and the strip of the timeline under them at the same width. Its right
  column (236 to 280 px) holds the score card and, under it, the small 3D view.
  The band is as tall as the videos need at that width, up to 46% of the height
  above the tabs (`TOP_SHARE` in `views/recording.js`; `fit()` in `stage.js`
  sizes the videos), and the tabs take the rest. The score card is as tall as
  its content, and the 3D view gets what is left (at least 88 px,
  `SCENE_MIN_PX`). If the card would not fit above the 3D view, the band grows to
  at most 54% (`CARD_SHARE`); only beyond that does the card scroll. In the card,
  the name of a count wraps and its value with the unit stays on one line.
- While the Timeline tab is shown, the band takes at most 30%
  (`TOP_SHARE_TIMELINE`) and the timeline draws its curves as tall as the tab
  allows, between 48 and 140 px (`curvesHeight()` in `recording/timeline.js`).
  This keeps the event rows and a curve in view together at 1440x900 and at
  1280x800. Drag the line between the band and the tabs (`.dash__divider`), or
  move it with the arrow keys, to set the share by hand. That share is the display
  preference `topShare` and applies to every tab until a double-click (or Home)
  clears it. The timeline toggles that are set once (Cycles, Moving and handling,
  Each hole) are in its "Rows" menu; the kinds of event stay as chips beside the
  curves.
- A table drops columns before it scrolls sideways. The Range of motion table is
  controlled by a container query on `.rom`: under 1120 px it drops the Typical
  column (the bar shows it), the status word (the mark stays) and the word "Plot"
  (the small curve is the button). A comparison becomes denser
  (`.compare__scroll--dense`, measured in `views/compare.js`) when its columns
  would not fit: the status word and the first reason move to the hover help and
  the dates take two lines.
- The Assistant never takes room from the videos unless asked. From 1360 px it has
  a panel on the right (`ASSISTANT_SIDE`), opened and closed with the "Assistant"
  button in the header. It starts open only from 1500 px (`ASSISTANT_OPEN_PX`),
  and whether it is open is remembered. In a narrower window its report and chat
  are two more tabs. Beside the open panel, two videos are each at least about
  360 px wide. The two panels are built once and moved between the side and the
  tabs (`placeAssistant()`), so no id is ever on the page twice; a browser test
  scans every page for that.
- On a recording's page the chat panel fills its pane. The conversation is its
  only scrolling part, with Clear above it and the question box and a one-line
  notice under it. It follows the newest turn until the clinician scrolls up
  (`showLatest()` in `assistant/chat.js`). The report panel offers "Include range
  of motion" only for more than one recording (`reportRom` among the display
  preferences; sent as `rom` to `/api/report`).
- Tabs come from `tabs()` in `dom.js`: arrow keys move between them, the pane is
  a labeled tab panel, and the tab last shown is remembered per row of tabs. A tab
  is built when it is first shown. A link can name the tab (`?tab=timeline`), a
  moment (`?t=12.4`) or a measure (`?measure=peak_speed`, which opens its tab and
  highlights it): `link.recording(patient, recording, { tab, t, measure })`.
- The videos and the 3D view are shown together; there is no switch between them.
  The 3D view is a small picture: beside the videos where the row has room,
  otherwise under the score. Its "Larger" button makes it the large picture, with
  the videos stacked beside it, and "Smaller" puts it back (`sceneLarge` among the
  display preferences). It cannot be hidden. While it is small, the wheel zooms it and it draws
  the cameras without their names; its list of views names them.
- The "Trust" chip at the top of a recording shows Overall and opens the checks on
  the Overview tab (`link.checks()` leads there from other pages).
- The checks that affect the score (`affects_score`) are listed first. Overall is
  the worst of their statuses and the score's own; when the score alone sets it,
  the panel says so. The other checks, including the test's remarks and the
  cameras' unreadable images, follow under "Not counted in Overall" in a quieter
  style.
- A check that asks the clinician to do something (`asks`) is shown at the top of
  the recording instead, under the header, whether or not it affects the score.
  Such a check asks to choose the hand, confirm the test, check what the cameras
  see, check what another hand did in the timed part, or check in the video
  something the reading of the test flagged (its `checks`). Those that affect the
  score come first, and those with the same label share one banner. The banners
  are not printed, so the printed sheet lists these checks. On screen, when only
  such checks set Overall, the panel says that they are at the top.
- A check that asks is its reason followed by its request. While it asks, the
  score card leaves out any reason of the score or of a count that the check
  repeats, on screen and on paper. If that reason is what makes a value unreliable
  or unavailable, the line shown with the value points to the request instead.
- Once the review answers a check (the hand or the test is chosen), the server
  sends it without `asks`, as a plain statement. The page reads the checks again
  after each saved change of the test or the hand: the banner disappears
  immediately, and the item stays in the panel until the test has been read again.
- The server stores everything that belongs to a patient's record (review, note,
  marks, an edited report, the chat's conversation) and every setting, including
  the reviewer's name. The browser keeps only display preferences: the text size,
  the tab last shown, the curves chosen, the keys of the marking mode.
- A mark is a moment or a span (`t_end`), with an optional kind and a few words.
  Marks are made on the Annotations tab, with M, or in the keyboard marking mode,
  where one key marks the playhead with one kind. The clinician can change the
  keys and their kinds; Z removes the newest mark. Marks are saved with the
  review, drawn on the strip and on the timeline, printed, and exported with the
  events from the server (`marks.json`, `marks.csv`).
- The Timeline tab draws the contents of the result against time: the events by
  kind, the numbered cycles, hand tracking, the marks, and up to two of the curves
  in `curves.series`, each against its own axis (the second on the right). A cycle
  the server marks uncertain is dashed and has a "?", which the readout under the
  pointer explains. A curve is drawn according to its status: plain when measured,
  dashed when estimated, gray when unreliable. Where it has no value the line
  stops, and nothing is joined across the gap. The axis of a curve stays the same
  at every zoom level. The strip above the tabs always shows the whole recording
  and the part the Timeline tab is zoomed to.
- The result also lists each joint's lowest, highest and range among the measures
  (group "Range of motion", keys `rom_<joint>_min`, `_max`, `_range`). They are
  shown once. The Measures tab and the printed sheet show one line or table for
  the joints instead of those rows. A link to any of them (`?measure=`) leads to
  the joint's row on the Range of motion tab. The measure lists of Trends and
  Compare offer a joint once, as its range, with "lowest" and "highest" as two
  small boxes after it.
- The Range of motion tab shows each joint's lowest, highest, range and typical
  angle with one status for the joint, on one scale for all joints. A result from
  before the joints were measured says so in a sentence. Nothing on the page ranks
  an angle or a measure as normal or not.
- A review and an interpretation are each saved as a whole, so a read that
  overtook a save would later undo it. Within a page, nothing is requested from
  the server while a save is unanswered. After a reload, the new page reads a
  record again until it holds what the old page was still sending
  (`readAfterLeaving()` in `api.js`).
- The answer to a saved review says whether an analysis will read it
  (`analysis_queued`): either the quick steps were queued again, or an analysis
  already queued or running reaches the test after the save. Only then does the
  recording view watch the queue and say that its results are from before the
  change. If the recording has not been analyzed as far as its hand positions and
  nothing is queued, a change the analysis reads waits for the next analysis, and
  the confirmation says so. A note, a mark, an exclusion or the clinician's own
  score is stored and shown, and nothing else happens.
- A recording can be put in scope for Compare, Report and Chat only when its
  analysis is complete and up to date (`state` is `ready`) and built from the
  latest correction. A recording queued while the list is shown is removed from
  the choice as soon as the page learns of it from the queue, which it polls only
  while something is being analyzed. If the server still refuses a selection (409:
  a recording is being analyzed, or its result is older than the latest
  correction), the Compare and Report tabs show the server's sentences unchanged,
  under "The recordings could not be compared" and "The report could not be
  written", with a link back to the patient's list.
- A recording whose result is older than the latest correction
  (`older_than_review`) says so above its videos, and in the patient's list in
  place of its score, with a "Read the test again" button; the server's sentence
  uses the same name. The list's "Analyze everything that is waiting" includes it.
  If its analysis failed, is out of date or is not complete, that state's banner
  is shown instead, and analyzing it again also reads the test again (the server
  takes care of that). The same action is under the score of every analyzed
  recording, for a result older than the test rules in Settings, which the server
  cannot detect.
- A comparison shows what the server computed: the value each change is counted
  from (`base`), the changes, and which rows are scores with a direction. The app
  does not compute any of it again. Counts that describe the recording or the
  evidence rather than the patient (`diagnostic`) have a heading of their own.
- The server names what it reports. A count next to the score, including the
  penalties, is shown under its name in the result's `count_labels`, and sentences
  from the server (notes, reasons, progress) are shown unchanged.
- A camera is "Camera A" when Settings names it A (its `name`), otherwise "Camera
  <serial>"; the server has already put the names into its sentences. No camera is
  assumed to be in any particular place. The 3D view draws only the cameras that
  have a `position` (those used for 3D). Its named views ("From above", "From the
  patient's side", "From camera A") find the patient's side from the direction the
  tested hand points (`patientSide()` in `scene3d.js`), not from which camera is
  the reference. A result computed with a reference camera other than the one now
  named in Settings (`older_than_settings`) is out of date, and its banner says
  why.
- The report is laid out from the server's sections. Text the software wrote is
  one short statement per line, under a bold line for each recording (`role:
  "lead"`); text the language model wrote is laid out as prose and labeled.
  Selecting a sentence (pointer, Enter or Space) goes to what it refers to: the
  moment (shown small after it), the measure, or both in one `onRef` call
  (`sentenceNode()` in `assistant/parts.js`). Only a sentence that names several
  moments has a small button for each. The part the short sentence leaves out
  (`detail`) is its hover help. On the recording page a moment seeks the videos
  and a measure opens its tab and highlights it; on the patient's page a moment
  opens the recording there (`?t=`, `?measure=`) and a measure is shown in
  Compare. The copied and the downloaded text follow the same layout.
- An event the detector lists but does not count in the score (`evidence.counted`
  is false: a block thrown over, a carry by another hand) is drawn gray and struck
  through on the timeline and has no number. When selected, it says "Not counted
  in the score:" with the detector's phrase for why (`evidence.why_not_counted`);
  in the list of events that phrase is under its name. Its flags are remarks on
  the event itself and are shown like those of any other event. The numbering of
  the counted events skips it. Only three things from an event's evidence are put
  into words: the cameras that saw it, what its time was taken from, and whether
  and why it counts. The rest are the detector's working figures and are not
  shown.
- The server numbers holes, peg places and compartments from 0. Every such number
  shown to a person goes through `siteNumber()` in `format.js`, which counts from
  1 as the server's sentences do. An event's title names its place only when
  events of its kind went to more than one place in that recording; the details of
  a selected event always name it.
- Anything the clinician has not entered is `null` in the review and stays `null`
  through every other change. Zero is an entry: penalties of 0, 0 and 0 state that
  none occurred.
- Reference material (the key to the hand drawn on the videos, the key to the
  timeline, the keyboard shortcuts) is in the Key popover of the transport.
- Sizes are in steps: spacing from `--space-1` to `--space-5`, type from
  `--text-xs` to `--text-xl`, all relative to the text size chosen at the top of
  the page (`--text-size`). One accent color; the status of a value never depends
  on color alone. Focus is always visible, and nothing is animated for a reader
  who asked for reduced motion.
- Plain scrolling over a video or the 3D view scrolls the page. Zooming takes Ctrl
  or Cmd with the wheel, or a pinch (`wheelZoom()` in `canvas.js`).
- Nothing makes a page wider than the window. A table that can be wider is in a
  `table-scroll` box and scrolls sideways on its own; in a window as narrow as a
  phone the pictures of a recording are stacked.
- The recording, the comparison and the report print as a document a clinician
  can file: whose results they are, the results and the tables, without the
  pictures, the rows of the timeline or any controls. A recording prints from a
  sheet of its own (`sheet.js`), whichever tab is shown: the score with its
  reasons, the counts, every measure, the range of motion, the checks, the note
  and the marks. The report prints alone from its Print button, on either page.
  The comparison prints as it is shown, so a list closed on screen is not printed.
- Words on screen are for clinicians, in American English: "hand tracking", "both
  cameras", "analysis".
- When the installed app runs the server (`can_quit` in `/api/system`), the bar at
  the top has a Quit button. The app then keeps running with no tab open, so the
  set-up page says how to quit it.

## Checking a change

`tests/test_webapp.py` runs the app in a headless Chrome or Chromium on synthetic
recordings. It covers:

- every view and every tab of a recording at phone and laptop widths, with no
  script error and nothing wider than the window;
- a recording that fits a wide window with only its tab scrolling;
- the tabs by keyboard, by address, and remembered;
- hover help in place of opened text;
- the playback speeds;
- the curves of the timeline, their readout, zoom and the event filter;
- the measures by group, and a link to one measure;
- the range of motion and plotting a joint;
- marks as moments and spans with kinds, by button and by key, and their export;
- the text size;
- the Assistant's panel;
- an event that is not counted and why, and who made an attempt;
- notes, remarks and the checks that ask something, each once on screen and once
  on paper, whatever order the server's answers arrive in;
- a result older than its review and "Read the test again";
- a setting the server refuses;
- the printed sheet, with a mark and with and without a note.

`tests/test_webapp_patient.py` does the same for the patient's page. Run them with
`python -m pytest -q --browser tests/test_webapp.py tests/test_webapp_patient.py`.
The rest is checked by hand.

Start the server, open the app, and go through one recording:

- Step frame by frame and see that the points stay on the hand in both videos.
- Play at each speed.
- Scroll the page with the pointer over a video, then zoom the video with Ctrl or
  Cmd and the wheel.
- Drag an end of the timed trial and watch the score follow once the analysis has
  run again.
- Add a mark, change its label and delete it. Mark a span, and a few moments with
  the keys of the marking mode.
- Choose a second curve on the Timeline tab, zoom in with Ctrl or Cmd and the
  wheel, and drag the window on the strip.
- Rest the pointer on a measure, a joint and a status.
- Type a note and leave the box; it should be saved with no message about an
  analysis. Type more and reload the page without leaving the box; the text should
  still be there.
- Select an event on the timeline and read its details. In a Box and Blocks Test
  with a block thrown over, select that event too.
- For a Functional Dexterity Test, state that no penalty occurred, enter one, and
  remove the entry.
- If a recording holds several attempts, choose another one to be scored.
- In the patient's list, select a value that is not simply measured, with the
  mouse and with the keyboard, and read its reasons. Check the recordings one by
  one; the box in the heading should check itself with the last.
- Look at the print preview of a recording (with a note and a long label on a
  mark) and of a comparison.
- Narrow the window to the width of a small phone (320 px): only a table may
  scroll sideways.

The browser's console should stay empty throughout.
