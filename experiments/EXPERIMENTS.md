# Experiments log

Motion-detection experiments for cutshot, newest last. **Update this file after every test**:
add an entry, save its plot in `images/` (numbered to match), and revise "Decisions so far".
These are experiments, not product code; thresholds were tuned by eye on one file.

Test footage unless stated: `media/DJI_20261129130943_0056_D.MP4`, one DJI Osmo Action 4 set
(about 16 minutes, 59.94 fps, H.265), tripod on bleachers. Script: `motion_plot.py`.

Known events in this file (times in seconds, from the plots and Kyle's review):

| Time | What it is |
|---|---|
| 0 to 3.6 | Camera settling at the start of the file |
| 48 to 56 | A person walking past or in front of the camera |
| 57.8 to 60.8 | Someone walking down the bleachers wobbles the tripod (Kyle, 2026-12-19) |
| 745.7 to 747.8 and 752.1 to 767.6 | Tripod knocked over and put back |
| 959 to 966 | Large camera move near the end |

---

## Kinds of experiment

Each entry says which kind it is:

- **Exploratory (real footage).** We look at real footage to see what a signal does, and tune
  by eye. Good for finding ideas, weak as proof: a handful of events on one file.
- **Controlled verification (generated clips).** We build clips where we know exactly what
  happens and when, run the detector, and compare its answer with the truth. This checks that
  a finding holds when we change one thing at a time (shift size, scene, frame rate), and it
  shows where the method breaks. It cannot show that the numbers suit real gyms.

A typical sequence is exploratory first, then a controlled check of what it found.

---

## Terms

- **Event:** a stretch of video where the whole picture jolts, as when the camera is knocked.
- **Classification:** the label the detector gives an event. The experiments use four:
  *blip* (too short to count), *moved* (the view is different afterwards), *returned* (the view
  is the same afterwards) and *unknown* (at the very start or end of the file, so there is no
  before or after to compare). These are labels, not code classes.
- **View change:** how different the picture is just after an event from just before it.
- **Wobble, bump, fall:** everyday words for what happened. A wobble leaves the view as it was.
  A bump or a fall changes it. The detector only tells "changed" from "unchanged".

---

## 01. Mean pixel change per frame

*Type: exploratory, real footage.*

**Hypothesis.** Plotting how much the picture changes from one frame to the next (mean absolute
difference of grayscale pixels, 160 px wide), smoothed over 1 s, shows rallies as long bursts and
dead time as lulls. Audio loudness drawn on the same axis shows whether sound agrees.

**Method.** Decode with PyAV at 160 px wide, 8-bit grayscale. For each frame take
`mean(abs(frame - previous frame))`. Smooth with a 1 s moving average. Overlay audio RMS
loudness in 0.5 s windows.

**Result.**

![Mean pixel change and audio loudness](images/01-mean-motion.png)

The blue line sits flat near 0.3 for the whole file, with spikes of 10 to 48 around 12.5 minutes
and at the very end. Rally structure is not visible. Audio loudness is busy but has no clear
on/off pattern either.

**What it taught us.** The mean is dominated by camera movement: a bumped camera changes every
pixel, so a few seconds of bump flatten everything a player does. The mean cannot be the rally
signal. Audio on its own is too noisy to read rallies from (consistent with "sound only
supports").

**What came next.** Use a signal that does not scale with how much of the picture moved, and take
camera bumps out of the line.

---

## 02. Percent of pixels changed, with a mean-change bump flag

*Type: exploratory, real footage.*

**Hypothesis.** The share of pixels that changed by more than a threshold (12 of 255) shows
rallies, because a few moving players change a few percent of the picture however still the
rest is. A mean change above 0.5 marks a bumped camera.

**Method.** Same frames as 01. Motion signal is `mean(abs(difference) > 12) * 100`. Frames whose
mean change is above 0.5 are called camera bumps, shaded red and set to NaN so they leave the
line.

**Result.**

![Percent of pixels changed with bump shading](images/02-robust-mean-bump.png)

The signal works: rallies show as bursts of 0.1 to 0.6 % with lulls near zero between them.
The bump flag does not: it marked 4,566 frames, including many thin single-frame stripes and
wide bands at about 0.8, 8.7 and 12.5 minutes. Most of these are people walking close to the
camera, not camera moves.

**Why it failed.** A mean over the whole frame measures how much changed, not how much of the
picture changed. A person close to the lens changes a large area and produces the same mean as a
shaken camera. 0.5 was set from the quiet baseline (about 0.3) and has no way to tell the two
apart.

**What it taught us.** The percent-of-pixels signal is the right basis for rallies (keep it). A
bump test must look at *where* the change is, not how big it is. Kyle also pointed out that
masking flagged frames removes real play from the line, which matters once the flags are wrong
or the camera only wobbles (see decisions).

**What came next.** Test whether a bump lights up the whole picture while a walker lights up
part of it.

---

## 03. Bump test by spatial spread (8 x 6 grid)

*Type: exploratory, real footage.*

**Hypothesis.** A bumped camera changes nearly every region of the picture, including the static
background. A walker changes only a few connected regions. So the share of grid cells that
changed separates the two.

**Method.** For each frame difference, split the 160 x 90 image into 8 columns x 6 rows. A cell
is active if its own mean change is above 1.0. A frame is a bump if at least 80 % of cells are
active. Both numbers were first guesses. The plot also shades, in green, frames the old mean
test flagged but the grid test did not.

**Result.**

![Grid-spread bump test; green marks frames only the old test flagged](images/03-grid-spread-bump.png)

Frames flagged fell from 4,566 to 683. Real bumps stand out clearly:

| Time (s) | Length | Peak active cells | Peak mean change | Verdict |
|---|---|---|---|---|
| 0 to 3.6 | 3.6 s | 0.98 | 6.9 | Camera settling |
| 745.7 to 747.8 | 2.1 s | 1.00 | 48 | Real bump |
| 752.1 to 767.6 | 15.4 s | 1.00 | 37 | Real bump (tripod knocked over) |
| 959.2 to 965.6 | 6.4 s | 1.00 | 21 | Real bump |
| 57.8 to 60.8 | 3 s | 0.94 (2 frames) | 2.8 | Tripod wobble from someone on the bleachers |
| 48.5 to 56.1 and other walker runs | up to 7.6 s | 0.17 to 0.79 | 0.5 to 2.2 | Walkers, correctly not flagged |

Real bumps reach a mean change of 20 to 48 with every cell active. The strongest walker runs peak at a
mean of about 2.2 and 0.79 of cells; the wobble (2.8, 0.94) sits just above them.

**What it taught us.**

- Spatial spread separates big bumps from walkers on this file, with a wide gap.
- The 57.8 s wobble is a small real camera shake, and it sits in the gap. It is the hard case:
  it flags for only 2 frames at 94 % of cells, and the mean change is small.
- Single-frame flags are noise. A bump must persist for more than a frame or two.
- One file does not tune the thresholds. `CELL_ACTIVE_MEAN` and `BUMP_CELL_FRACTION` are still
  guesses.

**What came next.** Kyle's review of 57.8 to 60.8 s (see decision 3): footage with a wobble must
stay in the cut whenever the rally is in play, so a bump flag can never remove footage. Next
test: the persistence logic (point D): require the grid flag to last several consecutive
frames, and check whether the picture returns to its earlier view afterwards.

---

## 04. Persistence and "did the view return?" (point D)

*Type: exploratory, real footage.*

**Hypothesis.** A real camera move leaves the picture in a new place and lasts more than a few
frames. A wobble or a passer-by is short and leaves the view as it was. So requiring several
flagged frames, and comparing the picture before and after the event, should separate the
57.8 s wobble from real bumps.

**Method.** `bump_persistence.py`. Same grid flag as 03 (80 % of cells active). Flagged frames
within 5 s of each other merge into one event (first try: 1 s). An event with fewer than 6
flagged frames (about 0.1 s) is a "blip". For the rest, build the per-pixel median picture of
the 1.8 s before the first flagged frame (ending 0.2 s earlier) and of the 2 s after the last
(starting 0.5 s later), and take their mean pixel difference. Above 2.0 is "moved", otherwise
"returned". The median hides players, so what remains is the background. Nothing is masked:
the plot keeps the motion line for every frame (decision 3).

**Result.**

![Events classified by persistence and view change; motion line unmasked](images/04-persistence-and-view-check.png)

With a 5 s merge gap:

| Time (s) | Flagged frames | View change (mean) | Classification | Reading |
|---|---|---|---|---|
| 0.6 to 1.6 | 36 | 3.95 | moved | Camera settling at the start (its "before" window is only 0.4 s of file) |
| 58.9 to 59.0 | 2 | 0.95 | blip | The bleacher wobble: the view did return |
| 745.9 to 763.7 | 458 | 24.6 | moved | The tripod knocked over, picked up and put back, one event |
| 962.1 to 965.6 | 187 | n/a | unknown | Runs past the end of the file, so there is no "after" |

With the first 1 s merge gap the knock-over came out as three events: two at a view change of
about 70, and a third (763.2 s, 9 frames) at 1.99, just under the 2.0 cut, so it was called
"returned" although it was part of the same knock-over.

**What it taught us.**

- Both checks put the wobble on the right side: it is only 2 flagged frames, and the view before
  and after differs by 0.95, against 4 to 70 for real moves. Either check alone is enough here.
- The first gap setting was wrong: one physical event (the tripod falling, being picked up and
  put back) must be one event, or its later pieces get judged against a mid-move view. The
  wide gap fixes it. The one-event view change of 24.6 suggests the tripod was not put back
  exactly where it was (not checked by eye).
- A 2.0 cut was luck in the 1 s run (1.99). With the 5 s gap nothing sits near it, but there are
  only four events, so it is not tuned, only not contradicted.
- The "returned" outcome must not be read as "safe, ignore". A wobble that moves the view by
  a pixel or two still shifts the picture, and some players near the edge of the frame could
  move out of view. It is a flag with a different colour, not a pass.

**What came next.** The thresholds (6 frames, 5 s merge, 2.0 view change) rest on four events
from one file. The next step is to test on other footage: the tripod on a different surface, a
bumped but not knocked-over camera, and another camera. Footage with a small real bump that
shifts the view by a few pixels is the case that would show whether 2.0 is right. That test was
built in experiment 05.

---

## 05. Generated shift clips: does D hold in a controlled setting?

*Type: controlled verification, generated clips.*

**Hypothesis.** The detector from 04 (grid flag, at least 6 flagged frames, then a before/after
view check) tells a bump from a wobble whatever the shift size, scene or frame rate, and its
view threshold of 2.0 is sensible. Suspected weak point: on a plain scene a small shift changes
few grid cells, so the 80 % flag may never fire.

**Method.** `shift_clip_test.py`. It builds 20 s clips (640 x 360, mpeg4) from a large grey
picture of waves plus two court lines, with three dark moving "players" and camera grain. At 8 s
the visible window shifts by a known amount, rattling at 6 Hz for about half a second. "Stay"
settles at the new position (a bump); "return" settles back at the start (a wobble). Variables:
shift size 3, 6, 13, 32, 64 px (0.5 % to 10 % of the width); scene "textured" or "plain" (a
nearly flat wall); 30 or 60 fps. 40 clips in all. Each is run through `analyse()` from
`bump_persistence.py` and judged. "true" in the plot is the before/after change measured at the
known moment whether or not the detector fired: it shows what a view check could see.

**Result.**

![Generated shift clips, by scene, mode, shift size and frame rate](images/05-generated-shift-clips.png)

| Scene and mode | Outcome |
|---|---|
| textured, stay (bump) | Found at every size, even 3 px. View change 9.7 to 41. |
| textured, return (wobble) | Never called a bump. No false alarms. View change 1.5 to 1.7. |
| plain, stay (bump) | 3 and 6 px: **missed**, no event at all. 13 and 32 px: **wrong classification** (called a blip). 64 px: found. |
| plain, return (wobble) | Never called a bump. |

Frame rate (30 or 60) made no difference to any outcome. In the plain scene the "true" view
change for a bump was 3.3 to 6.9, against 1.0 for a wobble, so the before/after check could
have told them apart even where the grid flag could not.

**What it taught us.**

- The suspected weak point is real, and it is the trigger, not the view check. A plain wall
  gives the grid flag too little to see, so a small real bump is missed or, for medium shifts,
  flagged for under 6 frames and dismissed as a blip. The 13 and 32 px blips had view changes
  of 6.2 and 7.3, which would have been called "moved" if they had been checked.
- On a textured scene the detector does well, including at a 0.5 % shift.
- The wobble side holds up: no wobble was ever called a bump. But wobbles in the generated
  clips read 1.5 to 1.7 at flagged events, only 0.3 under the 2.0 threshold. The real wobble
  read 0.95. The margin is thin, not generous.
- Frame rate is not a factor for this logic, at least between 30 and 60 fps.
- The step that decides "blip" ignores the view check, which is backwards: the view check is the
  stronger signal. Blips and unflagged events should be judged by how the view changed.

**Limits.** Synthetic pictures: sine-wave texture, whole-pixel shifts, grey only, and a
rattle model I chose. A pass proves the logic; it does not prove the thresholds for a real gym.
The "plain" scene is a guess at a hard case, not a measured one.

**What came next.** Candidate fix for the blind spot: make the view check the main decision.
Compare the picture before and after wherever the motion signal or grid flag suggests
something, and call a blip a bump if the view changed. Rerun this same grid of clips, plus the
real file, to see whether it closes the plain-scene gaps without turning the real 57.8 s wobble
into a bump.

---

## 06. Background drift scan: the before/after view check as the detector

*Type: exploratory on real footage, then controlled verification on the generated clips of 05.*

**Hypothesis.** Experiment 05 showed the grid flag is a poor trigger: on a plain wall a small
real bump never lights it, so the before/after check never ran. If the before/after check is
the detector itself, with no trigger in front of it, the plain-wall bumps are caught and the
real 57.8 s wobble is still not called a camera move.

**Method.** `drift_scan.py`. Every second, build a background picture: the per-pixel median of
the last 2 s of frames (the median hides players). Compare each background with the one 2 s
later. Where they differ by more than 2.0 mean pixel change, something in the background
changed. Merge neighbouring differences into one event, then compare the background just before
the event with the one just after it, and classify. Nothing is masked and no frame is
removed (decision 3).

Two versions of the final rule were tried, in this order:

- **06a, by mean change:** "moved" if the before/after mean change is above 2.0 (the threshold
  from 04).
- **06b, by spread:** "moved" if at least 80 % of the grid cells differ between the before and
  after backgrounds (the spread idea from 03, applied to a clean before/after difference).

**Result on the real file.**

06a flagged 9 extra events at 2.4 to 3.0 mean change as "moved", beyond the real camera moves.
Looking at the before and after pictures showed that the camera had not moved in any of them:
players were just standing in different places, one of them close to the lens.

![Before and after backgrounds, and their difference, for six events](images/06c-before-after-backgrounds.png)

In the picture, the rows from 363 to 843 s show a few bright blobs where people stand, and
nothing else. The 745 to 750 s row, the knocked-over tripod, shows the whole picture different.

The mean change cannot tell these apart: people standing elsewhere read 2.4 to 3.0 and the
camera settling at the start read 3.5, which is nearly the same. The share of the picture that
changed can:

| What happened | Mean change | Share of grid cells that differ |
|---|---|---|
| Players standing elsewhere (9 events) | 2.4 to 3.0 | 0.27 to 0.71 |
| Walkers and the bleacher wobble stretch (48 to 58 s), and similar events | 1.1 to 1.6 | 0.17 to 0.25 |
| Camera settling at the start of the file | 3.5 | 0.96 |
| Tripod knocked over (745 to 763 s) | 70 | 1.00 |

06b results on the real file: only the two knock-over events are "moved". Everything else is
"returned", except the first and last few seconds of the file, which have no before or no after
and are "unknown". The plot keeps the motion line for all frames.

![Drift scan on the real file, 06b](images/06a-drift-scan-real-file.png)

**Result on the generated clips (06b, the 40 clips of 05).**

![Generated shift clips, drift detector](images/06b-drift-scan-generated-clips.png)

| Scene and mode | Outcome |
|---|---|
| textured, stay (bump) | Found at every size, as before. |
| textured and plain, return (wobble) | No events at all, so no false alarms and no markers. |
| plain, stay (bump), 13, 32 and 64 px | **Found.** In 05 the 13 and 32 px cases were dismissed as blips. |
| plain, stay (bump), 3 and 6 px | Detected as an event, but **classified "returned"**: 0.42 and 0.56 of cells differ. |

Compared with 05, nothing is missed outright any more, and the two medium shifts that were
wrongly dismissed are now found. The two smallest plain-wall shifts are still wrong, but now
the tool at least sees an event there.

**What it taught us.**

- The before/after view check works as a detector without a trigger. It has no need for the
  grid flag and is blind to nothing that changes the background.
- Mean change is the wrong way to measure "the camera moved". It rises whenever anything large
  and still appears or disappears. The share of the picture that changed is the right measure.
- A limit that cannot be removed by tuning: a 0.5 % shift of a plain wall (3 and 6 px) changes
  0.42 to 0.56 of the cells, and players standing elsewhere on the real file change up to 0.71.
  The ranges overlap, so no single threshold separates them. A very small real bump on a plain
  wall looks, to this method, like a person who moved.
- The cost of that limit is small under decision 3: the footage is kept, and the worst case is
  a missing red marker. But the "returned" events in this file are not zero: 17 of them in 16
  minutes, and a few have view changes the reviewer might want to glance at.
- The wobble does not need its own handling: the bleacher wobble is not an event of its own. It
  sits inside the 48 to 58 s event, which comes out "returned", because a 2 s median ignores a
  2-frame jolt.
- Timing is coarse: each event is placed within a few seconds. Good enough to know that
  something happened, not good enough for a marker at an exact frame. A precise position needs
  a second step, for example the frame-to-frame jolt measure from 03 inside the event window.
- Speed: the scan took about 3 minutes on a 16-minute file, using several CPU cores. It makes a
  background for every second, and the medians are the cost. A coarser step or a cheaper
  background would be needed before it runs on a whole tournament.

**What came next.** Open choices for Kyle: whether "returned" events with a noticeable view
change (say 0.4 to 0.7 of cells) deserve a minor marker; how to place events precisely; and how
to make the scan faster. More footage, including a real small bump on a plain wall, is the test
that would settle the 3 and 6 px question.

---

## 07. Does whole-frame motion line up with the hand-marked rallies?

*Type: exploratory, real footage, checked against hand-marked rallies.*

**Hypothesis.** The motion signal from 02 (share of pixels changed) rises during a rally and
falls in dead time, so the marked rallies should line up with the motion bursts.

**Method.** Kyle marked 37 rallies by hand in `labels/DJI_20261129130943_0056_D.csv` (times to
the whole second, counted from the start of the file). `label_check.py` builds a per-second 0/1
"rally in progress" marker from
them and correlates it with (a) whole-frame motion, (b) the motion in each cell of an 8 x 6
grid, and (c) audio loudness. Seconds near a camera move (the fall around 745 to 767 s and the
file's start and end) are left out, because every cell changes at once there. I also tried
shifting the labels by up to 60 s in either direction, in case the clocks disagreed.

**Result.** The expectation was wrong on this file.

![Marked rallies over the whole-frame motion line](images/07a-labels-over-motion.png)

| Signal | Correlation with "rally in progress" |
|---|---|
| Whole-frame motion | -0.06 (none; slightly negative) |
| Audio loudness | +0.26 |
| Best single region of the picture (middle band) | +0.17 |
| Foreground regions (bottom, right) | down to -0.15 |

- The motion bursts are mostly **not** inside the marked rallies. They sit in the gaps, a few
  seconds before the next rally, and motion is low during the rallies themselves. Averaged
  around every marked start, motion peaks at the start and falls after it.
- No time offset between the labels and the video makes whole-frame motion match: the best
  positive correlation at any shift was 0.06, and the strongest relationship was a negative one
  at a shift of +5 s.

The frames show why:

![Frames inside and outside marked rallies](images/07b-frames-in-and-out-of-rallies.png)

This is a big gym with several games at once. The game being filmed is small and far from the
camera, while whoever is close to the lens changes most of the picture: the large figure at the
right edge at 2:02, the person striding past at 2:23.

**Correction (2026-12-19).** This entry first called that near-lens motion "people walking past".
Kyle checked the video: much of it is **our own server**, about to serve, because the camera
stands right behind our baseline. Confirmed at 1:51, 2:08, 2:30, 3:08, 3:35, 3:53, 6:06, 8:21,
9:56 and 10:51. When the other team serves (4:12, 4:28, 5:00, 5:36, 5:53, 13:47) nothing moves
near the lens. That explains why the bursts sit just before the rallies.

![Correlation of each region with a rally in progress](images/07c-region-correlation.png)

The map shows a weak positive band in the middle of the picture (rows 3 and 4, columns 4 to 6),
which is where the distant game is, and negative values in the foreground.

**What it taught us.**

- Whole-frame motion is not the rally signal on this kind of footage. It is dominated by
  whatever is nearest the lens.
- That does **not** contradict CLAUDE.md, which says *on-court* motion is the primary signal.
  On-court motion has not been tested properly yet: here it was only seen through coarse cells
  at 160 px wide, where the far players are a few pixels tall.
- Near-lens motion is a useful clue that a rally is about to start, but only for our own serves
  and only with the camera behind our baseline. It can add confidence, never be required.
- The experiments 01 to 06 conclusions about camera moves still stand. What fails is the use of
  the motion line for rallies.
- Region matters. A rally lives in a small part of the picture, and which part changes with the
  camera position and the gym. The tool cannot assume where it is (principle 5), so it would
  have to find it from the footage.
- Audio is the strongest single signal here, at +0.26. That is still weak, and CLAUDE.md warns
  that other courts at a tournament make sound unreliable.
- Limits: one file, labels to the nearest second, correlations at 1 s resolution, and the
  middle band was found by looking at the labels, so +0.17 is optimistic.

**What came next.** Look at the court itself: a larger picture so far players are visible, with
near-lens motion measured separately. First, one shared scorer (`rally_score.py`), so that every
detector is graded the same way. It also shows that padding limits the score. Even a perfect
detector can only remove this much of the dead time in this file:

| Kept before / after each rally | Most dead time removable |
|---|---|
| 2 s / 0 s | 89 % |
| 2 s / 2 s | 78 % |
| 2 s / 4 s | 67 % |

---

## 08. Which motion to watch: on-court, near-lens, or ignored

*Type: controlled verification on generated clips, then exploratory on real footage (one file, 37
marked rallies).*

**Hypothesis.** Motion on the court itself follows the rallies, once far players are large enough
to see and whoever is near the lens is measured separately. **Pass mark, written down before
scoring:** a rally second has more motion than a dead second at least 80 % of the time (3 s
smoothing). 50 % is a coin flip.

**Method.** `on_court_motion.py`, rules only, nothing trained:

- Compare pictures 0.1 s apart, chosen by timestamp (`sampled_frames.py`), at 320 and 640 px wide.
- A pixel moves if it changes by 4 times the file's own noise, and by at least 8 of 255.
- Cells of a 32 x 18 grid with at least 5 % moving pixels are active. Touching cells form a blob.
- A blob at least half the picture tall is near the lens. The rest is far motion.
- On-court motion is far motion inside the court area. That area was set in two ways: a box placed
  by eye (with the motion map visible), and an area **found by the tool**: the busy area nearest the middle of the picture,
  worked out again after each camera move.

The near-lens limit was first 0.25 of the picture height. Before any scoring, a heat map showed
that our own players were being called "near", because a group of them plus their floor
reflections is that tall. Most blobs are 1 to 6 cells tall and the confirmed near serves 10 to 17,
so the limit became half the picture (9 cells).

**Result on generated clips** (`on_court_clip_test.py`). The near person and the far players were
sorted correctly, a still clip gave zero motion, and 30 and 60 fps gave the same numbers.

**Result on the real file.** Every variant tried is listed. How often a rally second ranks above a
dead one, by smoothing:

| Signal | 1 s | 3 s | 5 s |
|---|---|---|---|
| 07: whole picture, 160 px | 55 % | 56 % | 56 % |
| 07: middle cells, 160 px | 69 % | 71 % | 70 % |
| Court box, 320 px, all motion | 81 % | 84 % | 83 % |
| Court box, 320 px, far only | 82 % | 86 % | 86 % |
| Court box, 640 px, all motion | 79 % | 82 % | 81 % |
| Court box, 640 px, far only | 81 % | **85 %** | 84 % |
| Court found by the tool, 640 px, far only | 80 % | **83 %** | 83 % |

**Passed.** Moving each setting (pixel change, cell share, near-lens height) up and down by 25 %
gave 82 to 85 % for the box and 79 to 84 % for the found court. The box scored 84 % before the
tripod fell and 82 % after.

![Court placed by eye and court found from motion](images/08a-court-by-eye-and-found.png)

![On-court and near-lens motion over the marked rallies](images/08b-on-court-motion-over-rallies.png)

**What it taught us.**

- On-court motion is a real rally signal, as CLAUDE.md assumed. 07 failed because it looked at the
  whole picture.
- The tool can find the court without help here, including after the tripod fell, and it left out
  the neighboring court. It assumes people point the camera at their own game.
- The clearest pattern is the **start**: players go still, then motion jumps at the serve. Motion at
  least doubled, from the low of the 4 s before to the high of the 4 s after, at 33 of the 36 starts
  that could be checked (92 %), but at only 12 % of the 579 other seconds more than 4 s from a
  start. It is not caused by the near/far split: with all motion in the box the rates are 89 % and
  7 %. Over the file there are 46 separate jumps, and 35 have a marked start within 2 s. The
  doubling rule was chosen after seeing the plot, so it is exploratory. It shows for far serves
  as well as near ones. Two exceptions (5:17, 10:36)
  just miss. The third, 11:59, shows no jump at its marked time (see Kyle's review).
- The **end** is harder. Most rallies are followed by a second bump as players celebrate, walk and
  send the ball back, sometimes as strong as play (4:00, 5:10, 9:48, 11:27). High motion alone is
  therefore not enough to call something a rally.
- Splitting off near-lens motion helps only a little (2 to 3 points). Looking at the court and at a
  larger picture did most of the work. 320 px was as good as 640 px.

**Limits.** One file, one gym. The near/far split is not clean: a server's blob can merge with the
court behind them, and 12 % of active court-box cells end up labelled near. Two far serves (5:53,
13:47) had blobs 10 and 14 cells tall. The result does not depend on it, since all motion in the box
also passes. The box was placed by eye on this file. 85 % is a ranking score, not
a detector result: it says nothing yet about rallies missed or dead time removed.

**Kyle's review (2026-12-19).**

- The found court is right in all three pictures. At 14:23 our own server stands outside it, so
  serves from our side start outside the court area.
- 11:59 is marked correctly. The other team serves and we miss the receive, so the point is over
  almost at once. The later motion is our team grouping up and the line judge fetching the ball.
  **A point can have no motion jump at all.**
- 1:22 is a team huddle with the line judge crossing the camera, and 1:38 is the huddle breaking up.
  Neither is a rally, though both look like one.
- 4:00 and 11:27 are the team grouping up after a point and walking back into position. The marked
  ends are right, so strong motion after a rally is normal here.

**What came next.** Experiment 09: the still-then-jump pattern as the start of a rally, and what
separates the end of play from the grouping-up after it. It must also handle quick points like
11:59. The jump alone would lose that one, so a missing jump cannot be proof of dead time
(principle 1). The stillness before the serve, or sound, may still mark it.

---

## Decisions so far

Lightweight decision record. Status is "provisional" until tested on more than one file.

1. **Rally signal is the percent of pixels changed, not the mean change.** (From 01 and 02.)
   Status: provisional. Reason: the mean is swamped by camera movement. Consequence: the
   threshold (12) and analysis width (160 px) are still tuned only on Action 4 footage.

2. **Camera bumps are detected by how much of the picture changes (grid spread), not by how
   much changes overall.** (From 02 and 03.) Status: provisional. Reason: separated bumps from
   walkers on this file by a wide margin. Consequence: the 8 x 6 grid, 1.0 cell threshold and
   80 % share are guesses. Single-frame flags are not trusted: an event needs at least 6
   flagged frames (exp. 04).

3. **A bump or wobble flag is a flag, never a reason to drop footage.** (Kyle, 2026-12-19.)
   Status: decided. Reason: the tripod on bleachers wobbles when people walk past, and play
   continues; guiding principle 1 says a missing rally is worse than extra footage.
   Consequence: bump frames are "motion unknown, keep", not "no motion". Experiments 02 and 03
   still set those frames to NaN in the plot, which only hides them; the real cut logic must not
   treat a gap as dead time. Open: how to measure player motion during a wobble (for example by
   subtracting the estimated whole-picture shift).

4. **A camera event is classified by persistence and by whether the view returned.** (From 04.)
   Status: provisional, and largely superseded by decision 6. Flagged frames within 5 s merge into one event; fewer than 6 flagged
   frames is a blip; otherwise a median-picture comparison before and after (mean change above
   2.0) gives "moved" or "returned". Reason: it put the bleacher wobble (2 frames, view change
   0.95) apart from the real bumps (4 to 70) on this file. Consequence: only four events were
   tested, so all three numbers are guesses. These classifications choose the marker colour for review
   in Resolve; none of them cuts footage (decision 3). Events at the very start or end of a
   file have no before or after picture and are flagged "unknown".

5. **A bump detector based on the grid flag alone has a blind spot on plain scenes.**
   (From 05.) Status: found, not yet fixed. On a plain background, small and medium real shifts
   are missed or dismissed as blips, while the before/after view check could still see them. The
   rule "fewer than 6 flagged frames is a blip" in decision 4 should therefore give way to the
   view check. Consequence: a missed bump flag costs a review marker, never footage (decision 3).

6. **Camera moves are detected by the before/after background comparison, using the share of
   the picture that changed.** (From 05 and 06.) Status: provisional. Backgrounds are 2 s medians
   every second, compared 2 s apart, merged into events and classified "moved" if at least 80 %
   of grid cells differ before versus after. Reason: on the real file it found only the real
   camera moves (the knock-over) and called every player-standing-elsewhere event "returned"; on
   the generated clips it found every bump of 13 px (2 %) or more. Replaces the grid flag with
   persistence (decisions 2 and 4) as the detector. Known limit: a 0.5 % to 1 % shift of a
   plain wall is detected but classified "returned". Timing is only within a few seconds, and
   the scan is slow.

7. **Audio alone is not a rally signal.** (From 01.) Status: provisional. It stays a supporting
   signal only, as already stated in CLAUDE.md.

8. **Two classifications reach the reviewer: view changed and view returned.** (Kyle,
   2026-12-19.) Status: decided. "View changed" gets a red marker in Resolve, "view returned"
   a minor or no marker, and the marker shows how long the event lasted. A fall is not a third
   classification: it is a view change of long duration. Consequence: the experiments still
   use four labels (moved, returned, blip, unknown). "Blip" should fold into these two once the
   view check decides (see 05), and "unknown" stays a flag for review.

9. **Whole-frame motion is not the rally signal; on-court motion is still the candidate.** (From
   07.) Status: found on one file. Whole-frame motion showed no relationship with the marked
   rallies because whoever is near the lens dominates it, often our own server. Consequence:
   measure on-court and near-lens motion separately. The camera-move detection of decision 6 is
   unaffected.

10. **No trained models until simple rules are ruled out.** (Kyle, 2026-12-19.) Status: decided.
    Reason: CLAUDE.md principle 3, simple methods first. Consequence: detectors are readable
    rules with named settings, and the hand-marked rallies are used only for scoring.

11. **On-court far motion is the rally signal, measured in a court area the tool finds itself.**
    (From 08.) Status: provisional, one file. Reason: it ranks rally seconds above dead ones 83 to
    85 % of the time, against 56 % for the whole picture. Consequence: the court is worked out again
    after each camera move. Near-lens motion is kept as a separate, optional clue.
