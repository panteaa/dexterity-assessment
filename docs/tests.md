# How each test is read

Each test has its own module in `src/ue_assess/tasks/` (`nhpt.py`, `bbt.py`, `fdt.py`).
The module's docstring describes the method in full, and every threshold is a named
constant with the measurement behind it. This page covers what a clinician needs to
know: what the score is, how it is found, what can be corrected in the app, and where
the method reaches its limits.

Three rules apply to all three tests.

- **The apparatus is the evidence.** What changed at the apparatus (a hole filled, a
  block arrived, a peg turned over) is the fact. The tracked hand only shows *when*,
  within the time span the apparatus allows, and *which hand*.
- **The apparatus is measured, not assumed.** Its place, size, height and spacing are
  found in each recording, so boards and boxes of other makes can be read, and a board
  or box that is pushed during the test is followed.
- **Nothing is forced.** There is no expected number of pegs or blocks per second, and
  an unfinished test is reported as unfinished. A recording may hold a demonstration or
  a practice run before the timed trial. Every attempt found is listed and the last one
  is scored; the clinician can choose another. (For the Nine-Hole Peg Test this is the
  last completed attempt, or else the one that got furthest; for the Functional
  Dexterity Test, the last that left a peg turned.) What happened in the other attempts
  is shown on the timeline but not counted.

  Only the size of the hands can show who made an attempt, the patient or someone
  demonstrating, and only where two cameras measured it. Each test reports this where it
  can, as described below. The software does not assume which of two such hands is the
  child's. Each test takes the hand that did most of the test as the patient's. If that
  hand is the larger of the two and the smaller one also worked at the apparatus, the
  clinician is asked who did the test, and the score and the counts that go with it are
  estimates.

Every event on the timeline that is not counted in the score shows why: it came before
the start, it was made by another hand, its hole already had a counted peg, and so on.
Whatever makes a score uncertain is listed with the score, as its reasons, and is not
repeated in a note. The software reports what it noticed about a recording in three
ways. *Notes* are about things that can change the score, and they lower the trust in
the recording as a whole. *Remarks*, such as another attempt in the recording, do not.
*Checks* ask the clinician to look at something in the video (who did the test, when it
began). A check affects the score as a note does and is shown at the top of the
recording.

On a recording's page the clinician can set, for every test: which test it is, which
hand did it, the start and the end of the timed trial (by dragging them on the
timeline), their own score (timed with a stopwatch or counted), a note, marks on moments
or spans of time, and whether the recording is left out of comparisons. For the
Functional Dexterity Test the penalties can be set too. After a change to the test,
hand, start, end or a penalty, the software reads the test again (between the new start
and end, where those changed) and computes the movement measures again. A note, a mark,
an exclusion or the clinician's own score is stored without reading the test again. The
clinician's own score is shown and compared beside the software's; it does not replace
it.

Recordings are compared only with recordings of the same test, done with the same hand
and scored the same way. A Box and Blocks count over a different length of time is a
different score and is not compared, whether the length was set for the clinic or
changed by moving the start and end of one recording.

## Nine-Hole Peg Test

**Score.** The time from the first touch of the first peg until the fingers let go of
the last peg in the dish, after all nine pegs were put in and taken out again. The time
to place all pegs is reported with it: from the same start until the ninth hole is
filled.

**How it is read.** The board is found as a raised slab with nine holes on a square
lattice. Each camera reads each hole, many times a second, as empty (the dark hole is
seen, or the depth sensor shows bare board where a peg would be), filled (the depth
sensor shows a peg standing, or the hole is gone with bare board around it), or *cannot
tell* (a hand, a sleeve or another peg is in the way). A peg going in or coming out is a
hole changing state; the event's time span runs from the last look at the old state to
the first look at the new one with the hand away. Pegs are counted by holes: each hole
counts one peg put in and one taken out, so a board of nine holes never shows ten pegs.
Of the pegs put into a hole, the one that stayed counts; of the pegs taken out, the last
one seen seated. A peg pushed into the mouth of its hole and lifted out again before it
was seated, a peg taken out and put back, and fingers lying over a hole that is already
empty are shown on the timeline but not counted. A peg does not move by itself. A hole
that seems to lose its peg and get it back with nothing within reach of it (as when the
camera is knocked) is treated as misread for that time, for as long as a knocked camera
shakes (1.5 s at most). Over a longer stretch, a hand that was not tracked may have
moved the peg, so the change is counted.

**Which attempt.** An attempt ends when the board is empty again and the hand has gone
back to the dish. In each attempt, the hand most often at the holes is taken to be the
patient's. A peg put in or taken out by a hand that is clearly another person's, while
the patient's hand was tracked out of reach of it, is shown but not counted. If the
patient's hand was not tracked at that moment, the peg counts: an examiner's hand
steadying the board beside the hole may have been the only one seen there.

The attempt scored is the last one in which all nine pegs went in and came out without
such help. A practice run before the test, a peg put in and taken out again afterward,
or a run that another person's hand helped to finish is therefore not mistaken for it.
If no attempt got that far, the one that got furthest is scored (most holes filled, then
most emptied again). If the scored attempt is not simply the last one in the recording,
a remark explains why it was chosen. If another person's hand left a hole of the scored
attempt unfilled or not emptied, a note names the hole, and the patient did not complete
the test.

Where two cameras measured the size of the hands, each attempt is labeled as the
patient's or another person's, by comparison with the hand of the scored attempt. This
does not change which attempt is scored, so a completed run by an examiner can be the
one reported. If its hand is clearly larger than another hand that put pegs in or took
them out, the clinician is asked who did the test, and the time and the counts are
estimates.

**Start and end.** No start or stop signal is recorded. The start is when the fingertips
first get down to the pegs at the dish. (The dish is wherever the working hand goes
between holes.) This includes a touch on the way in, up to 15 mm beyond the farthest
place where the hand turned for the other pegs. A hand lying low on the table farther
out, waiting beside the dish to begin, is not treated as being at the pegs unless it
slides along the table into the dish.

The end is when the hand that brought the last peg back lets go of it in the dish. That
is when, after coming down over the dish, its fingertips rise by more than a peg's
thickness from where they stayed, or the hand leaves the dish at that height. If the
hand does not come over the dish, the same is read at the dish's edge, which makes the
time *estimated*.

Where the fingertips do not show the release, the end is taken as the moment the hand
came down over the dish, which is about when a peg dropped from above leaves the
fingers. This applies in four cases: the fingertips stayed more than four pegs'
thickness above where they got down to the pegs earlier in the test (a peg held standing
on the pile, or dropped from above it); the hand rose well away from the pegs and came
back; it took along the first peg of another attempt; or it was lost from sight while it
was down there. If the hand stayed over the dish for more than half a second, the result
explains why the moment was not seen. If it stayed down at the pegs that long, the
result says that the peg may have been let go earlier.

The extent of the dish is known only from where the hand went for pegs. The end is
therefore found again with the dish taken 5 mm smaller and 5 mm larger, which is about
how uncertain that extent is. If the end moves by half a second or more (the two moments
are compared to the millisecond, as times are reported), the time is *estimated*, with
the reason that the moment the hand brought the last peg to the dish is uncertain. The
start is checked the same way. A peg lying in a pile cannot be distinguished from the
pile, so the moment it lands is taken from the hand, and the time the hand stays over
the dish is reported as the span in which the peg was let go.

A start and end set by the clinician replace those found. Whatever lies between them is
scored, regardless of which attempts it belongs to; pegs before the start or after the
end are shown but not counted. If that span includes pegs of more than one attempt, a
note says so, whether or not the other attempt's pegs count: the time then runs from one
attempt into the next and is not the time of a single try at the test. If only the end
is set, the start is that of the last attempt under way by then (one with a peg in a
hole). If only the start is set, the end is that of the first attempt with a peg going
in or out after it. If the cameras did not see the scored pegs through to the end of the
test, a time is reported only when the clinician set both the start and the end, and it
is marked *estimated*.

**Time to place all pegs.** The ninth peg is the one that went in last. A peg went in
when the fingers that brought it left it, if the hand shows that (its fingertips were at
the hole once while the hole changed, or the hole was seen changing under them).
Otherwise it went in at some moment between its hole last being seen empty and its peg
first being seen standing with the hand away. A peg put in out of sight, or under a hand
that stayed at it, may therefore have been the last even though another is timed later.
The board was full no earlier than the latest moment at which any hole could have been
filled, and no later than the latest moment by which every hole was filled. If that
leaves the moment open by more than half a second, the time is *estimated* and reports
by how much. If it is open by more than two seconds, or the start depends on a choice
the cameras could not make, the time is *unreliable*. It is reported whether or not all
the pegs were taken out again.

**Trust.** The time is *measured* when two cameras saw the hand at the dish at both ends
and fixed both moments to within half a second. It is *estimated* when the result states
an assumption: the hand lingered at the pegs, only one camera saw it, it came only to
the edge of the dish, the start or end moves with the assumed extent of the dish, or a
peg was never seen in its hole with the hand away. It is *unreliable* when the cameras
had to choose between moments they could not distinguish; a check then asks the
clinician to look at that moment in the video. A board that moved by more than half the
spacing of its holes also raises a check (only positions it held for a fifth of a second
or longer are counted): the clinician is asked to confirm that the holes drawn stay on
the holes.

**Limits.** A peg held in a hole and fingers lying low over an open hole look alike;
such events are flagged and shown as inferred. A board lifted on one side, as when a
stuck peg is pulled out and the board comes with it, looks like such fingers at the open
holes next to that peg. For that moment those holes can show on the timeline as a peg
put in and taken out, flagged in the same way. Pegs as thin as those of the standard
plastic board may not show in the depth image; whether they do is determined in each
recording. A peg dropped into the dish cannot be distinguished from one put down and
straightened. A last peg dropped from just above the pile, or held standing on the pile
by its top, with the hand then hovering there before it leaves, can look like a peg put
down. The end is then taken as the moment the hand leaves, late by as long as it
hovered. The moment the fingers leave a peg is read from the tracked fingertips
moving away from it. Where the fingers stay beside the peg, this can be early by up to
about half a second. The dish is taken
5 mm smaller and larger because that is how far its extent varies in the median
recording. In recordings where it varies more, a start
or end that would move with a wider dish is not flagged. Fingertips as low as the pegs
and up to 15 mm beyond the dish's extent count as at the pegs, because the
first peg can be fetched from just beyond it. A hand resting that close to the dish
before the test therefore starts the test early.

## Box and Blocks Test

**Score.** The number of blocks carried over the partition, one at a time, in the 60
seconds of the test (the length is a setting). A carry counts when the fingertips went
over the partition.

**How it is read.** The box is found as walls of equal height around a rectangle, with a
taller ridge across it. Two things are followed independently. One is the hand: its
fingertips go down to the blocks and then cross the partition plane to above the other
compartment. That is one trip, however often the hand wavers on the way. The other is
the box: blocks arriving in one compartment and leaving the other, read from depth
whenever nothing reaches in. A crossing of the hand is a carry if the box supports it.
The carry is *confirmed* when a block was seen to arrive (or, where the receiving
compartment could not be seen, to leave the heap), and *single* when none was (blocks
can land where no camera sees them). A block that comes over while the fingertips stay
on the near side was thrown; it is listed but not counted. A block that arrives while
the hand was not tracked is counted, and marked, if an arm was seen reaching in or if
the receiving compartment was out of sight for part of that time. It is not counted if
the compartment was in plain view and nothing reached in. A carry made by a hand other
than the one doing the test is listed but not counted.

**Another person's hand.** The tracker can follow one hand as several, when it lost the
hand and found it again. These are treated as one hand unless they are a left and a
right hand, were followed at the same time for more than a second, or are clearly
different in size. Where two cameras measured the size of the hands, a hand more than a
third larger than the one doing the test, or smaller in the same proportion (an adult's
against a young child's), is another person's. Its carries are listed as such and not
counted. The attempts, which are made by the hand doing the test, are the patient's.

The hand doing the test is the one that made the most carries in the timed part. Among
hands that made equally many (none, for example), it is the one whose fingertips ranged
furthest over the box there. The timed part is the one the clinician set or, if none is
set, the one found for the hand that made the most carries in the whole recording. If
the hand doing the test is the larger of two such hands, as when an examiner
demonstrated more carries than the child then made, the clinician is asked who did the
test, and the block count and the other counts are estimates. Moving the start and end
to the child's carries makes the child's hand the one doing the test, and its carries
count.

In three situations another person's hand that reaches in while the patient's is away
(an examiner demonstrating, for example) can be mistaken for the patient's, and its
carries are counted: with one camera, between hands of about the same size (an adult's
and an older child's), and for a hand the two cameras saw too briefly to measure.

**Start and end.** No start signal is recorded. The test is taken to begin with the
reach that fetched the first block, marked *estimated*, and to last the length of the
test. Drag the start on the timeline if the test began at another moment, and the count
follows. Dragging the end makes the timed part shorter or longer than the test. The
blocks are then counted over that time, the score is named after it ("Blocks in 45 s" in
place of "Blocks in 60 s"), and it is compared only with counts over the same time.
Carries before the start or after the end are listed but not counted. If no start is
found there is no count, but the carries in the whole recording are still reported.

**Trust.** Time for which the recording has no frames, or in which the box could not be
made out (while it was moved, for example), is added up. If it comes to more than one
carry at the patient's own pace, the count is *unreliable*; otherwise it is *estimated*.
The same applies to time missing at the end, when the recording stops before the time is
up. Carries known from the blocks alone make the count *estimated*, and *unreliable*
when they are more than half of it. Three other things also make the count *estimated*.
The first is carries for which the hand was seen crossing but no block was seen to
arrive. The second is a second or more of the test in which no fingertip could be
located to within 30 mm. (The quality panel shows the share of the test in which the
palm was tracked to within 15 mm; the fingertips can be lost while the palm is not.) The
third is a table seen by one camera only; the quality panel reports this for the whole
recording, and the count lists it as a reason only when nothing else makes it an
estimate. Reasons that make the count unreliable are listed first. A carry in progress
at the end counts if the fingertips crossed the partition before the time was up.

**Limits.** A block let go with the fingertips past the partition plane counts, however
high above the partition and however little past it; a human scorer may judge such a
carry differently. An empty hand cannot be distinguished from one holding a block. A
hand that comes from the blocks and passes over the other compartment without one, as
when it is lifted away over the box after the test, looks like a carrying hand there and
is treated as a carry whose block was not seen to arrive. Within the timed part it is
counted; after it, it is listed and adds one to the carries in the whole recording. If
the blocks of a practice run are not put back before the test, the practice run merges
with the test: its first reach is taken as the start, and the clinician has to move it.
The software distinguishes an arm reaching into a compartment from a block in flight by
what is above the opening: an arm covers at least 20 cm² at 3 cm above the walls.
Both values were set on an adult's reaches in the demo recordings (the smallest covered
63 cm²). No child's reach has been measured; a small child's hand and wrist would cover
about half as much. If a reach does not register as an arm, a block that arrives in
plain view while the hand is not tracked is left uncounted.

## Functional Dexterity Test

**Score.** The time from the start until the last of the sixteen pegs is back in its
hole turned over. Penalties are entered by the clinician (5 s for turning the palm up to
help, 5 s for touching the board to help, 10 s for a dropped peg) and are added to give
the total with penalties. These are the rules for adults (Aaron and Jansen 2003). The
result is also reported as pegs per second (pegs turned divided by the total time),
which is what Gogola et al. (2013) recommend for children, without penalties. The test is stopped after a time limit (120 s, a setting);
when a test runs past it, the number of pegs turned by then is reported as well.

**How it is read.** The pegboard is found as round bumps on a block, on a square grid.
The two end faces of a peg differ in color; which face is which is learned from the
recording, not assumed. Each camera looks at every peg many times a second: the depth
sensor shows whether a peg is in its hole with nothing in front of it, and the color of
its top shows which face is up. Each look gives one face, the other face, no peg, or
*cannot tell*; events are the changes between those states. The depth sensor can read
the top of a dark face far lower than that of a light one, or not at all. A black face
can read centimeters lower than the light face, at times below the surface of the block,
where an empty hole reads, and how low it reads can change during a recording. Whether a peg is in
its hole is therefore read from its side, which reads the same with either face up. The
top only has to show nothing higher than the top of that peg reads with that face up
and, for the face that reads lower, nothing as high as where the other face reads. A
peg's return is timed when it is first seen back in its hole. Its lift is hidden under
the gripping fingers, so the tracked hand places the lift within the span the board
allows.

**Start and end.** The start is when the hand sets off toward the first peg from where
it rested. If it paused over the board before touching the first peg (waiting for "go",
perhaps), the result reports how much shorter the time would be if it were counted from
the end of that pause. The end is when the last peg is first seen back in its hole,
turned. A start or end set by the clinician replaces the one found. If a peg was turned
before that start, or after that end, there is no time for the whole board; the result
says so and names the pegs.

**Trust.** An event is *confirmed* only when both cameras saw the state that followed
it. A hand at the peg confirms nothing, because a hand in the wrong place is the usual
cause of a misreading. The time is *estimated* as long as no start signal is recorded,
and also when the last peg was hidden for more than half a second as it was put back,
when only one camera saw it turned, or when a peg could not be read before it was
handled. A peg that could not be read at any time makes the time *unreliable*, along
with the pegs turned, the total with penalties and the pegs per second; it is listed
first among their reasons. With one camera, the quality panel reports that for the whole
recording. The time and the counts list it as a reason (no reading of a peg could be
checked against a second view) only when nothing else makes them estimates.

**Another person's hand.** The patient's hand is taken to be the one at the pegs most
often in the attempt reported. Where two cameras measured the size of the hands and
another hand is more than a third larger, or smaller in the same proportion (an adult's
against a young child's), that hand is another person's. An attempt it made, such as an
examiner's demonstration, is listed as theirs, and its events are not counted. A peg it
turned during the patient's attempt, while the patient's hand was tracked away from that
peg, is not counted as turned. That leaves the test without a time, and a note names the
peg. If the hand taken as the patient's is the larger of the two and the smaller one
also handled pegs, as when an examiner demonstrated the whole test after the child's
try, the clinician is asked who did the test, and the time and the pegs turned are
estimates. With one camera, between hands of about the same size, or for a hand the two
cameras saw too briefly to measure, it is not known who turned a peg, and every turn
counts.

**Limits.** Penalties are not detected. For the clinician to check, the app marks three
things: a peg handled while the palm faced up, another hand at the board while a peg was
out of its hole, and a peg put back with the same face up (a possible dropped peg). The
direction the palm faces is read only where two cameras located the hand. None of these
marks changes a number. A board pushed or turned during the test is followed, and the
push is reported. A fingertip as dark as the dark face, held over a peg turned light
side up, can be distinguished from that face only because it reads as high as the light
face's top. Where its depth reads lower, or where the two faces read within a centimeter
of each other, it can be mistaken
for the dark face; the peg then shows as put back unturned and turned once more.

## Repeatability

The reference camera chosen in Settings sets only the coordinate frame and the clock
that results are reported in. Even so, the camera calibration and the reconstruction of
the hand do not treat the two cameras alike: the relation between them is fitted at the
reference's instants, the hand is sampled at the reference's frame rate, and a hand seen
by one camera alone is taken from the reference first. The three demo recordings,
analyzed again on Dec 6, 2026 with the other camera as the reference, gave the same
scores to within 0.01 s (47 and 47 blocks, 24.05 and 24.04 s, 23.01 and 23.02 s), the
same notes, checks and reasons, and the same calibration grade. The relation between the
cameras moved by 0.05 to 0.10 degrees and 0.4 to 1.0 mm, event times by 1 to 4.5 ms at
the median and by up to 444 ms for one Functional Dexterity Test lift, and 20 of the 49
measures by up to 8 percent of their value. The largest changes were in the Box and
Blocks Test, where the share of time spent handling was 10.3 and 9.5 percent and the
peak speed 1.23 and 1.19 m/s, and in the widest thumb-to-index opening in the Nine-Hole
Peg Test, 42.9 and 41.3 mm. A difference of this size between two visits can come from
the choice of reference camera alone, so keep the same reference camera through a visit
and from one visit of a patient to the next.

## How these were checked

No recording of a patient has been analyzed yet. The analysis was checked on one
demonstration session of a healthy adult: the three tests with the right hand,
recorded with the layout described in [camera-setup.md](camera-setup.md). The software
was also developed on these recordings. Counted and timed from the video frame by
frame, the trials gave 47 blocks, about 24.0 s and 23.05 s; the analysis reports 47
blocks, 24.05 s and 23.01 s, each *estimated*.

What has not been checked: children, patients with cerebral palsy, the two-camera
analysis beyond one session, other clinic rooms, other camera layouts on real
recordings, and apparatus of other makes.
