# Movement measures

The score of a test (a time, or a number of blocks) comes from that test's detector
and is described in [tests.md](tests.md). The movement measures describe how the
tested hand moved during the test, in numbers that can be followed from one recording
of a patient to the next. They are computed in `src/ue_assess/measures.py`; every
threshold named here is a constant there, with the measurement behind it in its
comment. The timeline's curves and the joints' range of motion are built in
`src/ue_assess/curves.py` from the angles defined in `src/ue_assess/rom.py`.

Nothing is compared with a norm, because no reference values for these measures
exist for the patients this app is meant for. No value is called better or worse either:
whether a faster, straighter or shorter movement is progress depends on the patient
and on the therapy goal. Only the test score has an agreed direction.

## Movements

Measures taken over a whole recording mostly restate how long the recording was and
how much of it was tracked. Everything here is therefore computed per *movement*:
one trip of the hand from one place on the table to another (from the dish to a
hole, from one compartment to the other).

1. One point of the hand is followed: the wrist, or the center of the palm when the
   wrist was tracked less than 90% of the time and the palm was tracked longer.
   Samples whose position is uncertain (estimated error above 15 mm) count as not
   seen. Gaps up to 0.15 s are bridged; a longer gap splits the path. The palm swings
   about the wrist and reads faster (its median peak speed was 12 to 21% above the
   wrist's in the recordings the software was developed with). A measure taken from
   the palm is therefore compared only with measures taken from the palm, and the
   comparison says so.
2. Each continuous stretch is low-pass filtered at 6 Hz and resampled at 120 samples
   per second, so a movement gives the same numbers whether the cameras ran at 30 or
   at 60 frames per second.
3. The places the hand went to are the points where its path, seen from above, turns
   back by at least 3 cm. A movement runs from one such point to the next. It starts
   when the hand gets going: the last time its speed was below the stop speed
   (0.05 m/s) before it had covered a quarter of the distance. It ends when the hand
   comes to rest, defined the same way. The time between two movements is handling.
4. Each movement is measured, and the app shows the median over movements with the
   interquartile range and the number of movements behind it.

The detector's events are not used to cut the path into movements. An event marks at
most one end of a movement, and an event that the hand hid while it happened is timed
no more precisely than the length of a movement.

In the Functional Dexterity Test the hand stays over the board and turns each peg
in place. There are no trips to measure, so that test gets only the time per peg,
the opening of the fingers, the workspace and the tracking measures.

## The measures

| measure | unit | what it is |
|---|---|---|
| Time per peg placed / removed / turned, time per block | s | Time from one completed item to the next, from the detector's events. |
| The same: variability | % | Standard deviation of those times as a percentage of their mean (coefficient of variation). Not trusted where the events are timed as loosely as the times differ from one another. |
| Movement time | s | Duration of one movement, as defined above. |
| Handling time between movements | s | Time from the end of one movement to the start of the next. |
| Share of time spent handling | % | Handling time as a share of movement plus handling time. |
| Distance per movement | cm | Straight distance between the two ends of a movement. Peak speed and movement time grow with it, so it shows whether two recordings asked the same of the hand. |
| Peak speed | m/s | Highest speed of the wrist in a movement. |
| Time to peak speed | % | How far into the movement the peak comes, as a share of its duration. |
| Smoothness (SPARC) | none | Spectral arc length of the speed during a movement (Balasubramanian et al., J NeuroEng Rehabil 2015, with the published parameters). One even rise and fall of speed gives about -1.4; every further change of speed makes the number more negative. |
| Smoothness (log dimensionless jerk) | none | Negative logarithm of the squared jerk summed over a movement, scaled by the movement's duration cubed over its peak speed squared (Balasubramanian et al. 2012 and 2015; dimensionless jerk after Hogan and Sternad 2009). A single even reach gives -5.3; a less smooth movement gives a more negative number. It depends on the third derivative of position, so tracking jitter lowers it more than it lowers the spectral arc length, and the more so the longer a movement lasts (the jitter's part of the sum grows with the fifth power of the duration). The software estimates what share of the summed jerk jitter alone would give, from what the filter removed from the positions: at a tenth or more the value is an estimate, at a half or more it is unreliable. In simulation a 25 cm reach with 1.5 mm of jitter read -6.7 when made in 0.6 s and -10.8 when made in 1.5 s, where -5.7 was right, so in slow movements this value mostly reports the tracking. |
| Sub-movements per movement | count | The rises and falls of speed that make up a movement: peaks of the speed curve that stand out from the dips beside them by a tenth of the movement's peak speed (and by no less than the stop speed) and lie at least 0.15 s apart. A count of one is a movement made in one go. |
| Path directness | none | Straight distance between the ends of a movement divided by the length of the path taken; 1 is a straight line. |
| Path planarity | mm | Root-mean-square distance of the wrist's path in a movement from the flat plane that fits that path best. A straight line or a single arc gives 0. |
| Height above the table | cm | Highest point the wrist reaches in a movement. |
| Movements with a pause | % | Share of movements in which the wrist was still on the way for at least 0.2 s. |
| Workspace used, length and width | cm | How far the wrist ranged over the table along and across its main direction (2.5th to 97.5th percentile). |
| Irregularity of speed (sample entropy) | none | Sample entropy (Richman and Moorman 2000) of the wrist's speed over the timed part, with m = 2 and r = 0.2 times the standard deviation of the speed, on the speed curve at 30 samples per second after the 6 Hz filter. 0 is a speed that repeats itself exactly; higher is less regular. The value depends on m, r, the sampling rate and the filter, so it is compared only between results of this software. Not reported for less than 10 s of speed. |
| Widest thumb-to-index opening | mm | Largest distance between the tips of thumb and index finger in each cycle (the time from one completed item to the next). |
| Widest opening relative to hand length | % | The same as a share of the hand's own length, measured in the recording from the wrist to the tip of the middle finger; the measured length is shown with the value. |
| Hand tracked | % | Share of the test during which the wrist's position was known well enough to measure its movement. |

The lowest value, highest value and range of each joint angle are also listed with
the measures, in a group of their own; see "Range of motion" below.

The app shows up to four measures on the first screen of a recording: the times per
item, movement time and the share of time spent handling, and for the Box and
Blocks Test the peak speed. The Functional Dexterity Test has no trips, so its
first screen shows the time per peg turned and the widest thumb-to-index opening.
Every measure is on the Measures tab, by group.

## Curves of the timeline

The timeline draws the signals the measures were computed from. All curves are for
the tested hand, on one timeline of 30 samples per second that starts with the
recording, and are written to `curves.f32` (one column per curve, NaN where a curve
has no value). Each curve is built the way the measures are: samples that were not
located, or located too uncertainly, count as not seen; gaps up to 0.15 s are
bridged; each continuous stretch is filtered at 6 Hz; and nothing is carried across a
longer gap. Every curve has its own status and reasons, judged over the timed part of
the test.

| curve | unit | what it is |
|---|---|---|
| Wrist speed | m/s | Speed of the followed point (the wrist, or the center of the palm; the reasons say which). |
| Tip speed of the thumb and of each finger | m/s | Speed of each fingertip: the finger's own movement added to that of the hand. |
| Wrist acceleration | m/s² | Size of the second derivative of the wrist's position. |
| Wrist jerk | m/s³ | Size of the third derivative. Always an estimate at best: each derivative magnifies tracking jitter. |
| Wrist height above the table | cm | |
| Out-of-plane deviation | cm | Within each measured movement, the wrist's distance from the plane that fits that movement's path best. No value between movements. |
| Thumb-to-index opening | mm | Distance between the two fingertips, where both cameras located both. |
| Finger spread | mm | Distance from the tip of the index finger to the tip of the little finger, where both cameras located both. |
| One curve per joint angle | deg | See "Range of motion". |

The result also lists the cycles (one per event the score counts, numbered as the
score counts them) and the phases (each measured movement, and the handling between
two movements that followed one another directly).

A cycle is marked uncertain when its number may be in the wrong place on the
timeline. That is the case when its event was not seen happening, only inferred, or
when the span in which the event could have happened overlaps the span of the counted
event before or after it, so that the boundary between the two cycles is unknown.
How precisely an event is timed does not by itself mark a cycle. A rule based on
timing (half the event's span against a tenth of the cycle's length) marked every
cycle: a peg is out of sight for 0.3 to 1 s while the fingers put it in, so all 18
cycles of the demo Nine-Hole Peg Test and all 16 of the Functional Dexterity Test
were marked, and the mark distinguished nothing. With the rule in use, the demo
recordings have 2 of 18 marked (the ninth peg placed and the first removed, both
inferred: the hand stayed at the hole between them), 2 of 16 (the first two turns,
whose spans overlap by 0.07 s) and 0 of 48 (Box and Blocks). That the events of a
test are timed loosely is reported once, in the reasons of the time per item and of
its variability.

## Range of motion

Nineteen angles of the tested hand are followed through the recording:

- for the index, middle, ring and little finger, flexion at the knuckle (MCP), the
  middle joint (PIP) and the end joint (DIP), positive toward the palm;
- for the thumb, the angle at its knuckle (MCP) and at its end joint (IP), without
  sign, and the web angle between the thumb's first bone and the line from the wrist
  to the index finger's knuckle;
- the finger spread angle between the index and the little finger, seen flat on the
  palm;
- palm turn: 0 is palm down, 90 the palm upright, 180 palm up. The value rises as the
  palm turns up and falls as it turns down. It has no sign: thumb up and thumb down
  both read 90, and it does not show over which edge of the hand the palm turned;
- wrist flexion (positive) and extension (negative), and radial (positive) and ulnar
  (negative) deviation.

For each angle the result reports the lowest and the highest value over the timed
part of the test, their difference as the range, the median as the typical value, and
the number of samples behind them. The lowest and highest are the 2nd and the 98th
percentile of the curve, so that a few samples in which tracking slipped do not set
them. This is the motion the hand used in the test, not the most the joint can do.

### What these angles are, and are not

The angles are computed from the joint positions that the hand models found in the
pictures. Nothing was measured on the hand, and they are not goniometer
measurements. An angle between two short bones magnifies their errors: a joint placed
5 mm off at the end of a 30 mm bone turns that bone by 10 degrees. When both cameras
see a finger, expect errors of several degrees; when a finger is hidden from a
camera, more. The angles are meant for following one patient from recording to
recording under the same camera layout.

- The direction in which a joint bends is read from which face of the hand is the
  palm, and that depends on whether it is a left or a right hand. Until the side is
  known, the signed angles are not available; choosing the hand supplies them. When
  the side is based on a single indication (the hand's shape or the hand model's label,
  not both agreeing, and no hand chosen), the signed angles are estimates and say so:
  if the hand is mistaken for the other one, its flexion is read as extension.
- A finger angle is read only from samples in which both cameras located every point
  it needs. In a recording made with one camera the finger angles are computed and
  marked unreliable: one camera places a finger joint along its line of sight by
  depth alone, which is too coarse for the angle between two finger bones.
- Three kinds of sample are tracking errors and are left out: a sample that differs
  from its neighbors by more than 20 degrees, a joint bent beyond what any joint can
  do (more than 60 degrees backward or 150 degrees forward), and a hand whose palm
  reads more than a fifth longer or shorter than it does through the recording.
- The end joints depend on the shortest bones and are the least exact.

### The wrist

The tracked skeleton ends at the wrist, so the wrist's angles need the forearm from
another source. The forearm's direction is fitted to the depth pixels of the arm's
surface behind the wrist. The surface that continues from the wrist away from the
fingers is cut into slices, and a line is fitted to the slices' centers. The fit
starts at the wrist, so that other things in view (the trunk, the upper arm beyond a
bent elbow) are left out. No direction is found where the wrist is outside a depth
camera's picture, where too little of the forearm is in it, where what is seen is not
straight (a loose sleeve, an arm resting against something), where the line does not
lead to the wrist, or where the two cameras' directions differ by more than 20
degrees. The result then reports which of these was the main cause. With two cameras
the two directions are averaged.

The cameras see skin or a sleeve from one side, not the bones, and the hand's own
line (wrist to middle knuckle) is not exactly the forearm's when the wrist is
straight. In the three demonstration recordings the two cameras' directions for the
same instant differed by 7 to 11 degrees (median), and by more than 13 to 20 degrees
in one instant in twenty. The wrist's angles are therefore marked as estimates at
best, with the statement that they can be off by ten degrees or more, and are not
available at all where the forearm was not found.

The size of the wrist's angles has not been checked: no goniometer reading was
available to compare them with. With the wrist held far back and seen from above, the
hand models can assemble the hand wrongly; the forearm is then found in only part of
the test and the angles are marked unreliable.
Radial and ulnar deviation has not been checked against any known posture. Palm turn
was compared with the pictures only; it has no sign, so it does not show whether an
upright palm has the thumb up or down.

## How far each value can be trusted

Every measure carries one of the four statuses used throughout the app, with the
reasons in words. A reason is listed only for something that lowers the status. The
number of movements or cycles behind a value is shown with it as its n.

- **Too few movements, cycles or intervals.** With fewer than five, a median and its
  quartiles depend on one or two values; the value is marked unreliable and is not
  compared with other recordings.
- **Part of the test not tracked.** A value counts as measured when at least 90% of
  what it needs was usable, as an estimate down to 60%, and as unreliable below that.
  The handling time and the share of time spent handling need pairs of movements that
  directly followed one another. A movement that could not be measured removes the
  pair before it and the pair after it, and these two measures are judged by the
  pairs that remain.
- **Slow movements.** Because of tracking jitter, a hand that lies still never reads
  as exactly still. The slow first and last part of a slow movement therefore cannot
  be distinguished from rest, and a slow movement reads shorter than it was. In
  simulation, movement time read within 3% when the peak speed was 8 times the stop
  speed, 14% short at 4 times and 29% short at 3 times. Measures that depend on where
  a movement starts and ends (movement time, time to peak, smoothness, handling) are
  marked estimated below 8 times and unreliable below 4 times; peak speed, distance,
  directness and pauses, which are read between the ends, are marked at 4 and 2.5
  times. The height reached is not affected.
- **A hand that is never still.** With tremor or involuntary movement the hand never
  reads below the stop speed. This is detected and reported, and the values are
  downgraded.
- **Loosely timed events.** When the pegs or blocks were hidden while they were
  placed, the times per item say so.
- **Fingertips hidden from a camera.** The thumb-to-index opening is an estimate
  wherever one camera could not see a fingertip and placed it by guessing. This is
  often the case when the camera faces the little-finger side of the tested hand, as
  in the demonstration layout; see [camera-setup.md](camera-setup.md).

## What has and has not been checked

These measures were developed on three recordings of one healthy adult and on
simulated movements. On those recordings the ends of movements were within 0.12 s of
instants read by eye from the video, and the spectral arc length reproduces the value
published with the method. The thresholds for slow movements and for a hand that is
never still come from simulation. The log dimensionless jerk, the sub-movement count,
the distance from the plane of a path and the sample entropy reproduce their known
values on synthetic movements (a minimum-jerk reach, a movement made in two pieces,
white noise). No recording of a patient was available, so it is not yet known how the
measures behave with stiff, involuntary or very slow movement. Their repeatability
from one session to the next in the same person has not been measured. Until it has,
small changes between recordings should not be read as change in the patient.
