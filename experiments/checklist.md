# Export test results

Resolve version (Help > About): 21.2.2 build 9    Date: 2026-12-16    PC: temporary NVIDIA PC

Before importing anything:

1. In an empty timeline, place one marker of each color, then right-click the timeline >
   Timelines > Export > Timeline Markers to EDL. Compare it with `out/markers_start_01h.edl`
   (its syntax is a guess). Send Claude the exported file if they differ.
2. Drag `media/h265_check.mp4` into the Media Pool by itself to see whether free Resolve decodes it.
   Record: video and audio both play on the temporary NVIDIA PC; recheck on the AMD PC (the test clips are H.264, so a codec problem can't look like a format problem).

Then import each file into a new, empty project (File > Import > Timeline) from
`experiments/out/`. For `4_cuts.edl`, add both clips to the Media Pool first. For tests 4 and 5,
then right-click the timeline > Timelines > Import > Timeline Markers from EDL and pick the
`markers_start_...` file that matches the timeline's start timecode.

A failure in 2, 3 or 4 may be the adapter's fault and not the format's: the FCPXML writer adds
stray clips and colors only red and green, the FCP7 writer writes no colors, and the EDL writer
drops audio.

Expected timeline: set1 05:00-10:00, set1 15:00-22:00, 5 s gap, set2 10:00-15:00 (22 s total).
Burned-in frame numbers, first to last of each cut: SET1 300-599, SET1 900-1319, SET2 600-899.
Markers: blue (timeline) at 0:02, yellow at 0:05, red at 0:07, green "Set 2" at 0:17.

| Check                          | 1 OTIO | 2 FCPXML | 3 FCP7 XML | 4 EDL + markers | 5 OTIO + markers |
|--------------------------------|--------|----------|------------|-----------------|------------------|
| Imports at all                 | yes    |          |            |                 |                  |
| Cuts on the exact frames       | yes    |          |            |                 |                  |
| Links to the original files    |        |          |            |                 |                  |
| Audio present and in sync      | yes    |          |            |                 |                  |
| 5 s gap survives               | yes    |          |            |                 |                  |
| Clip markers: colors and names | yes    |          |            |                 |                  |
| Timeline marker appears        | yes    |          |            |                 |                  |
| Orange clip color (2nd clip)   | no     |          |            |                 |                  |
