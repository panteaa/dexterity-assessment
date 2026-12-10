# How the analysis works

A recording goes through six steps. Each step writes its result into the recording's
folder in the results folder and can be re-run on its own. Redoing a step makes the
steps after it run again.

| step | what it produces | typical time for a one-minute recording |
|---|---|---|
| video | one preview video per camera | a few seconds |
| hands | where each hand is in each camera's pictures | 4 to 5 minutes |
| calibration | where the table and the cameras are | 10 seconds |
| skeleton | each hand's joints in 3D over time | 1 minute |
| task | which test it is, what happened in it, the score | under a minute |
| measures | movement measures, the curves of the timeline, joint angles; the file the app reads | seconds |

(Times on an Apple M4 laptop, analyzing every frame.)

Two rules apply throughout:

- **Positions are measured, not assumed.** A joint's position comes from two cameras
  looking at it, or from one camera and its depth sensor. No model of what a hand
  "should" look like is fitted, so an unusual hand is reconstructed as it is.
- **Every result says how far to trust it**, with the same four statuses everywhere:
  *measured* (seen directly, by evidence that agrees with itself), *estimated* (worked
  out with a stated assumption), *unreliable* (computed, but on weak evidence) and *not
  available* (not computed, with the reason; `unavailable` in the result files).

## 1. Reading the recording

A recording holds a color/depth pair for every moment at which either stream of a camera
has a new image ([recording-setup.md](recording-setup.md) describes the format), so many
rows of `timestamps.csv` repeat an image. The reader reduces these to the distinct color
frames and the distinct depth frames, each with its own time stamp, and notes anything
irregular (frames the camera dropped, missing image files, a table cut off in mid-row).
Those notes appear in the app. Frames dropped during the timed part of the test leave
time without a picture, in which an event can be missed or its moment blurred. The
test's result therefore reports them among its notes, which affect the trust in the
score. A gap of a tenth of a second or less, from the frame before it to the frame after
(one or two lost frames at 30 frames a second), still places any moment in it to within
a tenth of a second, and is only a remark. What happened outside the timed part changes
nothing, so dropped frames and unreadable images there are not reported once the timed
part is known. A camera with no readable color image is left out of every step after the
preview video, as if the recording had been made without it, and the app says so; the
analysis then uses the other camera alone.

Color and depth of one camera are not exposed at the same instant (they are about half a
frame apart), and the two cameras are not synchronized with each other. Everything is
therefore paired by time stamp, never by frame number.

## 2. Hands in each picture

Two unrelated hand-keypoint models look at every color frame of each camera: MediaPipe
Hand Landmarker and RTMPose (which has its own hand detector and also looks wherever
MediaPipe found a hand). Each returns 21 points per hand: the wrist and four points
along each finger.

Neither model was trained on the hands of the patients this app is meant for, so
neither is trusted alone. Where both place a joint in the same spot, the estimate is far more
likely to be right; where they differ, that difference goes into the joint's error
estimate.

## 3. Where the table and the cameras are

The recordings carry each camera's factory calibration but nothing that relates one
camera to the other. That relation is recovered from the recording itself.

**The table.** Each camera measures the table top with its own depth sensor: a plane is
fitted to the median of fifteen depth images spread over the recording, with each point
weighted by the depth noise expected at its distance. That gives the camera's height
above the table and its tilt. Between recordings made minutes apart with untouched
cameras, the result was the same to within about 0.1 degrees and 1 mm.

The table is not always the largest flat surface a camera sees: with a wall close behind
a small table, or a table mostly covered by the apparatus, the wall can take up more of
the picture. The table is therefore taken to be the largest flat surface that the hand
works on, meaning that at least a fifth of the hand's positions lie within 30 cm above
it. If the hand works on none of the flat
surfaces, the app says so, marks the recording as unreliable, and does not compare its
score with other recordings.

**The two cameras.** Seen from above, all that is still unknown between two cameras is a
turn about the vertical and a shift along the table. These three numbers are solved from
the moving hand: every joint that both cameras see at the same instant must lie on both
viewing rays, and at the depth each camera measured there. Both cameras must be looking
at the same hand for this, so a frame is used only when it is clear which hand does the
test: it is the only hand in the picture, or it is the one that moves around while
another rests or steadies the apparatus. (Solving all six degrees of freedom from the
hand alone was tried and does not work: the hand stays in a small part of each picture,
and the table then comes out tilted by up to 12 degrees between the cameras.)

Each camera's depth reading at a joint lies on the skin, a little in front of the
joint's center. That offset is taken as 0.11 times the length of the palm as measured in
the recording (about 8 mm for an adult hand). Readings that belong to something else, a
finger in front of the joint for example, are left out.

The result is checked on the recording itself when there is enough of it: the hand
frames are split into alternating two-second blocks, the cameras are related using one
half, and the error is measured on the other. The app shows a grade:

| grade | held-out error | the two halves agree to | frames |
|---|---|---|---|
| good | 3 px or less | 1.5 degrees and 15 mm | at least 100 |
| fair | 6 px or less | 3 degrees and 30 mm | at least 40 |
| poor | anything else | | |

The check needs at least 100 joint positions seen by both cameras in each half. If the
cameras saw the hand together too briefly for that, or almost only within blocks of one
half, neither the held-out error nor the agreement of the two halves can be measured.
The grade is then based on the error of the fit itself and is at most "fair", and the
app says that the relation could not be checked on frames set aside for it.

One pixel is about 1.3 mm at the working distance. On the three recordings the software
was developed with, the held-out error was 1.2 to 2.2 px, and the camera relation found
independently in each of the three (the cameras were not moved) agreed to within 0.4
degrees and 5 mm.

None of this assumes where the cameras are placed. On simulated recordings with the
cameras' directions of view from 27 to 96 degrees apart, including one camera looking
straight down, the relation came out within about 0.06 degrees and 1 mm of the truth
every time. Joints were placed least exactly with the narrowest angle, where the two
lines of sight to a joint nearly coincide and determine its distance poorly: a median
error of 2.0 to 2.1 mm, against 1.4 to 1.5 mm for the cameras of the demo recordings.
The simulated hand hides none of itself, so this shows that the geometry works for any
of these layouts, not how well each sees a real hand.

With a "poor" grade the second camera is not used for positions, and the app says so. If
another recording of the same visit has a usable relation and both cameras measure the
table at the same height and tilt in both recordings, that relation is borrowed, checked
against whatever the current recording shows, and graded no better than "fair". The app
names the recording it was borrowed from and says whether the current recording showed
enough of the hand to check it. If a recording was calibrated before the one it could
borrow from, it is calibrated again in the same run once that one is done, so the
outcome does not depend on the order in which a visit's recordings are processed.

**Clocks.** The two cameras' time stamps come from the same computer clock, but each
camera's images take their own time to arrive. If the hand moved enough, the remaining
offset between the cameras is estimated (the two views fit each other best at the true
offset) and corrected. For cameras without a shared clock the offset is searched over
one second in either direction.

**The optional marker board.** If the printed board described in
[camera-setup.md](camera-setup.md#optional-the-printed-marker-board) is seen by both
cameras, the cameras are related through it instead, and the hand-based result is
reported next to it as a check. The relation found from the board is graded by how well
the board's corners fit and by how far its furthest sighting lies from it:

| grade | corner fit | furthest sighting |
|---|---|---|
| good | 0.5 px or less | 4 mm and 0.3 degrees |
| fair | 1.0 px or less | 8 mm and 0.6 degrees |
| poor | anything else | |

A sighting that far off would move a point at the working distance by the 3 px (good) or
6 px (fair) that the hand-based grade allows. A relation graded poor is not used, and
the cameras are related from the hand.

The world frame used from here on is the table: z points up out of the table top, the
origin is on the table below the reference camera, and x runs along the table in the
direction that camera looks. The timeline follows that camera's clock. The reference
camera is the one chosen in Settings, or otherwise the one whose serial number sorts
first. It is a convention, not a statement about where the cameras or the patient are:
positions are measured from each recording, and any camera can be the reference. On the
demo recordings, choosing the other one changed no score by more than 0.01 s but moved
event times by a few milliseconds and some movement measures by up to 8 percent (see
[tests.md](tests.md#repeatability)), so keep the same reference through a visit. A
camera relation is only borrowed between recordings that used the same reference. When
the two cameras cannot be related, the analysis uses one camera alone: the one whose
table the hand confirmed or, failing that, the one that saw a hand for longer. That
camera then serves as the reference, and the app names it.

## 4. Hands in 3D

All cameras' detections are brought onto one regular timeline (the cameras do not expose
at the same instants, so each camera's keypoints are interpolated in time). At every
instant:

1. Hands seen by the two cameras are paired by how closely their viewing rays meet.
2. A joint seen by **both cameras** is placed where the two rays pass closest.
3. A joint seen by **one camera** is placed on that camera's ray at the depth its depth
   sensor measured there, provided that depth is consistent with the rest of the hand.
4. Otherwise the joint is **missing**. Gaps shorter than 0.15 s are bridged by
   interpolation and marked; longer gaps stay gaps.

A depth image that cannot be read (a file cut short by a full disk or an interrupted
copy) is treated as an instant at which that camera's depth sensor measured nothing, as
it is in the calibration and in the reading of the test. The number of such images is
kept for each camera.

Where the two keypoint models number the knuckles of a hand in opposite orders (one of
them has mistaken it for the other hand), the two are never averaged. The other camera
decides which model to believe, if it sees the hand; otherwise the hand's side and the
layout of its knuckles in the picture just before and after decide. Where nothing
decides, only the joints both models agree on are kept.

Each joint gets an error estimate in millimeters, built from what was observed: how far
the two rays miss each other, how far the two models disagree, how much pixel noise
matters at that distance and viewing geometry, and whether something was between a
camera and the joint. A joint whose estimate is above 15 mm (about the width of a
fingertip) is drawn as uncertain.

A "hand" that one camera reports briefly at a spot where the other camera clearly sees
no hand is discarded, together with the left/right labels the detector gave it. This is
how a row of pegs mistaken for a hand is removed.

**Which hand is which over time.** Distances are measured in units of the hand's own
size, its span (the largest distance between two of its palm joints). One span, taken
from the recording's hands, sets what a hand can do in a given time. Where two cameras
measured a hand's span, that hand's own span is used to tell two hands from one hand
found twice, so a child's hands next to an adult's are judged by their own size. The
span is recorded for the recording and, where two cameras saw it, for each hand.

- A hand found at one instant is taken to be the one found at the instant before only if
  a hand of its size could have moved there in the time between, nothing else found is
  about as near, and no camera followed the two as different hands in its pictures. If
  no camera followed it from the one place to the other, it is not taken to be the same
  hand when it moved farther than two hands can be apart.
- One hand found twice, at the same instant or over a while in the same place, is kept
  once.
- A camera can lose a hand at the very moment another hand comes into view near it, and
  follow the newcomer instead. If the lost hand is found again a moment later near where
  it was, the track is cut at that moment and assigned again along with the other
  pieces. If the first or last instant of a track lies far from the rest of it, as if
  the hand had stopped dead from a dash or set off at one, that instant is discarded.
- Lost pieces are rejoined only where it is clear which hand they belong to. A rejoining
  is judged by how likely it is that a hand moving the way that recording's hands move
  would turn up at that place after that time. It is made only if it is at least ten
  times as likely as any other rejoining open to the same pieces. It is never made
  between a left and a right hand, between pieces seen at the same time in two places,
  or across a stretch in between that could be the same hand. A piece that could belong
  to either hand is left unjoined. No speed limit is set beyond what a hand can
  physically do: a slow patient who moves quickly while out of sight is still the same
  hand.
- A piece seen for less time than a bridged gap lasts (one hand reconstructed a second
  time, a false detection between misses, a glimpse of a hand) competes with another
  rejoining only if it would be found within a bridged gap of the piece it would
  continue. A piece seen for less time than a detector's flash lasts (45 ms) is placed
  once the longer pieces are joined, where it clearly belongs: in a gap of the hand
  whose path it lies on, at the end of a hand within a bridged gap, or nowhere. It is
  not given to the other hand merely because the hand it belongs to was already joined
  across it. Found that soon, a fast move of the hand and a flash beside it look alike.
  If such a piece is put into a gap of a hand only because it was found that soon, and
  part of it lies farther than the hand's span from the straight line between where the
  hand was lost and where it was found again, the piece stays with the hand but the
  hand's path is not drawn to it. A path drawn through a piece on that line is nearly
  the same as the path drawn without it. A path drawn to a piece off the line shows a
  move that may not have been made, because a flash, the hand's depth read on something
  else, and a hand that went out or up and came back all lie off the line.
- A detector can name the wrong side for up to a second at a time (MediaPipe did so for
  0.97 s on the right hand of a demo recording). A piece labeled as the other side that
  lies in a momentary gap of a hand, and fits that hand's path clearly better than
  anything else, is not given to the other hand.
- With two cameras the size of each piece is measured. Two pieces are never joined if
  their sizes differ by more than two pieces of one hand can differ with the same number
  of measurements. The limits come from one adult's hand, the only one two cameras have
  measured (the three demo recordings). Taking 10 consecutive measurements of its whole
  palm at a time, as a piece of track holds them, the medians of two such runs differed
  by up to 44%; over 30 measurements, by up to 21%. Each limit allows 9.7% more, which
  is how much that hand's size differed between two of its recordings (it was 8.08 cm
  across in the Box and Blocks Test, 7.36 cm in the Functional Dexterity Test): 59% over
  10 measurements, 33% over 30 or more. A 4-year-old's hand is about 0.55 of the size of
  an adult's. A therapist's hand that reaches in, demonstrates, steadies the board or
  hands a peg back for a sixth of a second or more at 60 frames a second is therefore
  kept apart from a young child's.

What this cannot do:

- With one camera, size cannot distinguish people: the depth sensor alone puts the span
  of one hand anywhere within a factor of about 1.4 between one-second stretches (up to
  2.9, in recordings at 30 frames a second). Another person's hand of the same side that
  comes into view while the patient's is out of view, to hand a peg back for example,
  can then be mistaken for the patient's.
- Size cannot distinguish an adult's hand from an older child's (a 14 cm hand and an 18
  cm one differ by 29%, less than one hand's measurements can differ), or one adult's
  from another's. The limits come from one adult's hand; a child's hand, measured by the
  same cameras, may vary more.
- Where a child's two hands lie side by side, one camera often cannot separate them in
  its picture. Reconstructed from the other camera alone, their size is not measured,
  and with an adult's hands also in view the resting hand can be mistaken for a second
  reconstruction of the other.
- With one camera and no left/right label, two hands that change places while both are
  lost are each mistaken for the other, because each is found nearest to where the other
  was lost.
- A label that names the wrong side for longer than a moment prevents a piece of a hand
  from being rejoined to it; the hand's track has a gap there instead.
- Where both models mistake a hand for the other hand at the same time, its fingers are
  swapped and its side is named wrongly; no camera can detect this.
- A hand that the detectors find only in bursts shorter than a flash, with gaps longer
  than a bridged gap between them, is not followed.
- A false detection found within a bridged gap after a hand is lost is taken into the
  hand's track, because a fast move of the hand is found just as soon. The hand's path
  is still drawn to it in three cases: at the end of a track, where it lies within a
  span of the hand's path across the gap, and where it lasted longer than a flash.
  Conversely, a hand seen only for a moment at the top of a move that rises or turns
  back by more than its span while it is lost (a block carried high over the partition,
  for example) has no path drawn to that moment, unless its position there is likely for
  a hand moving the way that recording's hands do.

**Left or right.** Two independent signals are used: the hand's 3D shape (fingers curl
toward the palm, which shows which way the palm faces and therefore the side) and the
label the detector gives. If they agree, or only one of them gives an answer, that is
the side. If they contradict each other, the side is left open and the app asks. The
clinician's entry overrides both.

## 5. The test

Described per test in [tests.md](tests.md).

## 6. Movement measures

Described in [measures.md](measures.md), with the curves the timeline draws.

## Range of motion

The measures step also follows nineteen angles of the tested hand through the recording.
The full list, the definitions and what was checked are in
[measures.md](measures.md#range-of-motion); this is the short version.

**What is measured.**

- For the index, middle, ring and little finger: flexion at the knuckle (MCP), the
  middle joint (PIP) and the end joint (DIP), positive toward the palm.
- For the thumb: the angle at its knuckle (MCP) and at its end joint (IP), and the web
  angle between thumb and index finger.
- The spread of the fingers (index to little), and the turn of the palm: 0 is palm down,
  90 the palm upright, 180 palm up.
- For the wrist: flexion (positive) and extension (negative), and radial (positive) and
  ulnar (negative) deviation.

For each angle the result reports the lowest and the highest value over the timed part
of the test, the range between them, and the median as the typical value. The lowest and
highest are the 2nd and the 98th percentile, so that a few samples in which tracking
slipped do not set them. This is the motion the hand used in the test, not the most a
joint can do.

**Fingers, thumb and palm** come from the 21 joint positions of step 4. Nothing is
measured on the hand itself, and an angle between two short bones magnifies their
errors: a joint placed 5 mm off at the end of a 30 mm bone turns that bone by 10
degrees. When both cameras see a finger, expect errors of several degrees; when a finger
is hidden from a camera, more. The direction in which a joint bends is read from which
face of the hand is the palm, so the signed angles need to know whether it is a left or
a right hand. A finger angle is read only where both cameras located every point it
needs; in a recording made with one camera the finger angles are computed and marked
unreliable. The end joints depend on the shortest bones and are the least exact.

**The wrist: the forearm from depth.** The tracked skeleton ends at the wrist, so the
forearm has to come from another source. Its direction is fitted to the depth camera's
picture of the arm's surface behind the wrist: the surface that continues from the wrist
away from the fingers is cut into slices, and a line is fitted to the slices' centers,
starting at the wrist. With two cameras the two directions are averaged. The wrist's
angles are taken between that line and the hand's own line from the wrist to the middle
knuckle: out of the plane of the palm for flexion and extension, within it for radial
and ulnar deviation.

**Its limits.**

- The cameras see skin or a sleeve from one side, not the bones, and the hand's own line
  is not exactly the forearm's when the wrist is straight. The wrist's angles are
  therefore marked as estimates at best, with the statement that they can be off by ten
  degrees or more.
- There is no value where the wrist is outside a depth camera's picture, where too
  little of the forearm is in it, where what is seen is not straight (a loose sleeve, an
  arm resting against something), where the fitted line does not lead to the wrist, or
  where the two cameras' directions differ by more than 20 degrees. The result reports
  which of these was the main cause.
- In the three demonstration recordings, the two cameras' directions for the same
  instant differed by 7 to 11 degrees (median).

**What was checked.** Not the size of any angle: none has been compared with a
goniometer. With the wrist held far back and seen from above, the hand models can
assemble the hand wrongly; the forearm is then found in only part of the test and the
angles are marked unreliable. Radial and ulnar deviation has not been checked against
any known posture. No recording of a patient was available.

The angles are for following one patient from recording to recording under the same
camera layout. They are not goniometer measurements, and the app compares them with no
reference values.
