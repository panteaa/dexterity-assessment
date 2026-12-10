# Set up the cameras and the table

The software measures where the table, the cameras and the apparatus are from every
recording, so nothing is calibrated by hand and no particular camera position is
required. Every layout tried on simulated recordings, each with both cameras seeing
the hand, was measured correctly. This page gives recommendations, with the reason
for each, and describes the layout of the demonstration recordings as one good
example.

**You need:** two Intel RealSense depth cameras of the D435 family on stands, a table
with a plain top, the test apparatus, and a chair for the patient.

## What helps the analysis

- **Both cameras see the whole apparatus and the hand, wherever it works, for the
  whole test.** A joint that only one camera sees is placed from that camera's picture
  and depth reading alone, less exactly than from two. A hand that neither camera sees
  is not tracked.
- **Views from clearly different directions.** When the two views cross at a wide
  angle, they locate a joint precisely. On simulated recordings, layouts with the
  cameras' directions of view from 27 to 96 degrees apart were all calibrated well
  (graded "good"). The narrowest layout placed joints least exactly: half of them
  within about 2 mm (1.4 mm in the demonstration layout) and nine in ten within
  about 6 mm (3 mm in the demonstration layout). The simulated hand never hides part of itself, so these runs show
  that the geometry works, not how well a layout sees a real hand.
- **Views that look down at a slant, not straight down.** The software reads from
  the side of a Functional Dexterity Test peg whether the peg is in its hole, and a
  camera that looks down at a peg more steeply than 70 degrees cannot see its side.
  The demonstration cameras looked down at the pegs at 30 to 44 degrees.
- **A table top the cameras can see.** Each camera measures its own height and tilt
  from the table, so leave a good part of the top bare and avoid a cloth with folds or
  a glass top.
- **Cameras that stay put during a recording.** The software relates the two cameras
  from the whole recording, so moving a camera partway through spoils it. Keep them
  still for the whole visit too: when the cameras cannot be related in one recording,
  the software can then borrow the relation from another recording of the same visit.
- **The same reference camera through a visit**, if you choose one in Settings (see
  [below](#tell-the-app-about-the-cameras)).

## The demonstration layout

In the demonstration recordings both cameras were across the table from the
patient, beyond the apparatus: one to the patient's front-left and one to the
patient's front-right, each aimed at the apparatus.

![Top view of the demonstration layout for a right-hand test: both cameras across the table from the patient, one front-left and one front-right, about 1.05 m apart, each aimed at the apparatus](images/setup-top.svg)

![Side view of the front-left camera: 45 cm above the table, tilted 37 degrees down, 59 to 67 cm from the apparatus; in the Box and Blocks Test the hand rose above the top of its picture](images/setup-side.svg)

These are the numbers the software measured in those recordings:

| | front-left camera | front-right camera |
|---|---|---|
| height above the table top | 45 cm | 46 cm |
| tilted down | about 37° | about 27° |
| distance to the apparatus, along the table | 41 to 54 cm | 61 to 72 cm |
| distance to the apparatus, straight line | 59 to 67 cm | 73 to 84 cm |
| side of the right hand it saw best | thumb side | little-finger side |

The cameras were about 1.05 m apart. Seen from the hand, their lines of sight were
106 to 110 degrees apart.

How it worked, over the timed part of each test:

| | Nine-Hole Peg Test | Functional Dexterity Test | Box and Blocks Test |
|---|---|---|---|
| hand seen by both cameras | 99.7% of the time | 99.0% | 78.8% |
| hand seen by neither camera | never | never | never |
| how well the cameras were related | good | good | good |

**Its strength: each camera sees one side of the hand.** The front-left camera saw
the thumb side of the right hand and the front-right camera the little-finger side.
In the Nine-Hole Peg and Functional Dexterity Tests the thumb and index fingertips
were hidden from both cameras at most 4% of the time, the little fingertip at most
7%, and the middle and ring fingertips up to 18%.

**Its weak point: the Box and Blocks Test.**

- The partition hides the hand from each camera while it is over the far
  compartment. The front-left camera saw the hand only 72% of the time over the
  compartment on the patient's right, and the front-right camera 87% of the time over
  the one on the left.
- The hand rose up to 36 cm above the table, and part of it was above the top of the
  front-left camera's picture 11% of the time. That camera was the closest to the box.
  Keep the camera nearest the box far enough back that the whole box and the space
  above it, up to about 36 cm above the table, fit in its picture. A replay of the
  recorded movement shows that moving that camera about 15 cm back would have been
  enough, and that tilting it up alone would not: from where it was, its picture
  was not tall enough to hold both the box and that space. Neither has been tried.

**For a test of the left hand**, mirror the layout, so that one camera still sees
the thumb side and the other the little-finger side. This has not been tried: no
recording of a left-hand test exists yet.

## Steps

1. **Clear the table top**, leaving a good part of it bare.
2. **Seat the patient and place the apparatus** in front of them as the test asks.
3. **Place the two cameras** so that both see the apparatus from clearly different
   directions, looking down at a slant. The demonstration layout above is a good
   start: both across the table, one front-left and one front-right, about 1 m apart,
   about 45 cm above the table, aimed at the apparatus.
4. **Check each camera's picture** in your recording program. Both should show the
   whole apparatus and the hand wherever it works, for the whole test; for the Box and
   Blocks Test, also the space above the box. The pictures below show part of each
   camera's view in a demonstration recording.

   ![What the two cameras see during a Nine-Hole Peg Test (cut to the apparatus)](images/camera-views.jpg)

5. **Check the light.** Ordinary room light is fine. Avoid a window or a lamp
   shining into a camera, and strong shadows of the hand on the apparatus where you
   can.
6. **Do not move the cameras during a recording**, and keep them still for the
   whole visit if you can.

## Tell the app about the cameras

Nothing has to be set. Under **Settings**, **Cameras**, two settings are optional:

- **Reference camera.** The analysis measures positions from the point on the table
  below this camera, and times on this camera's clock. Any camera will do, and the
  default (the one whose serial number comes first) is fine. Whichever you use, keep
  it for the whole visit and from one visit to the next. On the demonstration recordings the other choice changed no
  score by more than 0.01 s, but it moved event times by a few milliseconds (one by
  0.44 s) and some movement measures by up to 8 percent
  ([details](tests.md#repeatability)). A change also makes recordings analyzed
  earlier out of date until they are analyzed again.
- **Name.** A short name, such as A or left, is shown in place of the camera's
  serial number on every recording.

Cameras are listed by serial number once a recording made with them has been found.
To find out which number belongs to which camera, open a recording folder: it holds one folder
per camera, named by its serial number. Open the first picture in each
(`color_000000.jpg`) to see which camera took it. See also [Analyze your first
recordings](first-analysis.md#2-tell-the-app-where-things-are).

## What the software cannot see

- The cameras are aimed at the table. The software measures nothing about the
  trunk or the shoulders.
- A second hand in the picture is fine while it mostly rests, for example the
  patient's other hand steadying the apparatus. When two hands both move around, the
  software may not be able to relate the two cameras; the app then says so.

## Optional: the printed marker board

The software relates the two cameras to each other from the moving hand. Each
recording's page says how well that worked, under **How far to trust this
recording**, **Cameras**. If it often says less than "Both cameras agree on where the
hand is." in your room, or you want an independent check, use the printed marker
board:

1. Download [marker-board.svg](marker-board.svg). The drawing is 19 × 26 cm.
2. Open the downloaded file in a web browser and print it at 100% ("actual size",
   not "fit to page"). On A4 paper it fits as it is. On US Letter paper, also set
   the margins to **None**, or the board is split over two pages.
3. Measure the line marked 100 mm with a ruler. If it is not 100 mm, enter what it
   measures under **Settings**, **Cameras**, "Length of the check line on the printed
   marker board (mm)".
4. Glue the sheet onto something flat and stiff.
5. In a recording, lay the board flat on the table where both cameras see it for
   about three seconds (before the test is simplest), then take it away.

When both cameras find the board, the software relates the cameras through it and
reports how far the hand-based result was from it.

Next: [Record a session](recording.md).
