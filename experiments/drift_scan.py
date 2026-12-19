"""Experiment 06: decide "did the camera move?" by comparing background pictures over time.

Run with:  python experiments/drift_scan.py FILE.mp4 [--out PNG]

Experiment 05 showed the grid flag from 03 and 04 is a poor trigger: on a plain wall a small
real bump never lights up enough grid cells, so the before/after check never ran. Here the
before/after check IS the detector, with no trigger in front of it:

  1. Every STEP_SECONDS, build a background picture: the per-pixel median of the last
     WINDOW_SECONDS of frames. The median ignores players, who are in only some of the frames.
  2. Compare each background with the one WINDOW_SECONDS later. If they differ, something
     changed in the background (a camera move, or a person standing in view).
  3. Merge neighbouring differences into one event. Compare the background just before the
     event with the one just after it. Different: "moved". Same: "returned" (a person left, or
     a wobble settled).

Nothing here removes footage (decision 3 in EXPERIMENTS.md); events only get a classification.
Timing is coarse: an event is placed within a few seconds, not to the frame.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from bump_persistence import VIEW_MOVED_MEAN, median_picture  # noqa: E402
from motion_plot import (  # noqa: E402
    ANALYSIS_WIDTH,
    BUMP_CELL_FRACTION,
    PIXEL_THRESHOLD,
    active_cell_fraction,
    smooth,
)
from numpy.typing import NDArray  # noqa: E402

from cutshot.media import video_frames  # noqa: E402

WINDOW_SECONDS = 2.0  # how much footage one background picture uses
STEP_SECONDS = 1.0  # how often a background picture is made
# Two backgrounds one window apart count as "different" above this mean pixel change. The
# same 2.0 as the view threshold in 04: ordinary grain and players read about 1.0.
DRIFT_MEAN = VIEW_MOVED_MEAN
# The view "moved" if at least this share of grid cells differ between the before and after
# backgrounds. A camera move changes the whole picture; people standing elsewhere change a part.
# (A mean change test misfired on the real file: see EXPERIMENTS.md, experiment 06.)
VIEW_CELLS_MOVED = BUMP_CELL_FRACTION
MERGE_GAP_STEPS = 2  # differences this close together belong to one event
STEPS_PER_WINDOW = round(WINDOW_SECONDS / STEP_SECONDS)


@dataclass
class DriftEvent:
    earliest: float  # the change happened no earlier than this many seconds in
    latest: float  # and no later than this
    view_change: float | None  # mean pixel change, background just before versus just after
    view_cells: float | None  # share of grid cells that differ between those backgrounds
    classification: str  # "moved", "returned" or "unknown (file edge)"


@dataclass
class DriftResult:
    frames: list[NDArray[np.uint8]]
    times: NDArray[np.float64]
    exact_times: list[Fraction]  # the same times, exact, for smoothing
    changed: list[float]  # percent of pixels changed since the previous frame, for plotting
    events: list[DriftEvent]


def scan(frames: list[NDArray[np.uint8]], times: NDArray[np.float64]) -> list[DriftEvent]:
    """Find background changes and classify each. See the module docstring."""
    starts = np.arange(times[0], times[-1] - WINDOW_SECONDS, STEP_SECONDS)
    pictures = [median_picture(frames, times, s, s + WINDOW_SECONDS) for s in starts]
    # drift[k] compares background k with the one a window later (k + STEPS_PER_WINDOW).
    drift: list[float | None] = []
    for k in range(len(pictures) - STEPS_PER_WINDOW):
        a, b = pictures[k], pictures[k + STEPS_PER_WINDOW]
        drift.append(None if a is None or b is None else float(np.abs(b - a).mean()))
    flagged = [k for k, d in enumerate(drift) if d is not None and d > DRIFT_MEAN]

    groups: list[list[int]] = []
    for k in flagged:
        if groups and k - groups[-1][-1] <= MERGE_GAP_STEPS:
            groups[-1].append(k)
        else:
            groups.append([k])

    events: list[DriftEvent] = []
    for group in groups:
        first, last = group[0], group[-1]
        # The first flagged pair is the first whose later picture includes the change, so
        # picture first-1 is safely before it. The last flagged pair has a picture that is
        # still mixed, so picture last+3 is safely after it.
        before_i, after_i = first - 1, last + STEPS_PER_WINDOW + 1
        earliest = float(starts[first]) + WINDOW_SECONDS
        latest = float(starts[last]) + 2 * WINDOW_SECONDS
        if before_i < 0 or after_i >= len(pictures):
            events.append(DriftEvent(earliest, latest, None, None, "unknown (file edge)"))
            continue
        before, after = pictures[before_i], pictures[after_i]
        if before is None or after is None:
            events.append(DriftEvent(earliest, latest, None, None, "unknown (file edge)"))
            continue
        difference = np.abs(after - before).astype(np.float32)
        change = float(difference.mean())
        cells = active_cell_fraction(difference)  # type: ignore[arg-type]
        kind = "moved" if cells >= VIEW_CELLS_MOVED else "returned"
        events.append(DriftEvent(earliest, latest, change, cells, kind))
    return events


def run(video: Path) -> DriftResult:
    frames: list[NDArray[np.uint8]] = []
    exact: list[Fraction] = []
    changed: list[float] = []
    previous: NDArray[np.int16] | None = None
    for frame in video_frames(video, width=ANALYSIS_WIDTH):
        frames.append(frame.pixels)
        exact.append(frame.time)
        current = frame.pixels.astype(np.int16)
        changed.append(
            0.0
            if previous is None
            else float((np.abs(current - previous) > PIXEL_THRESHOLD).mean() * 100)
        )
        previous = current
    time_array = np.array([float(t) for t in exact])
    return DriftResult(frames, time_array, exact, changed, scan(frames, time_array))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, help="PNG to write (default: <video name>.drift.png)")
    args = parser.parse_args()

    result = run(args.video)
    print("earliest_s  latest_s  view_change  view_cells  classification")
    for e in result.events:
        vc = "      n/a" if e.view_change is None else f"{e.view_change:9.2f}"
        vcell = "   n/a" if e.view_cells is None else f"{e.view_cells:6.2f}"
        print(f"{e.earliest:10.1f} {e.latest:9.1f}  {vc}   {vcell}      {e.classification}")

    # The motion line is NOT masked (decision 3); events are shaded by classification.
    line = smooth(np.array(result.changed), result.exact_times, 1.0)
    figure, axis = plt.subplots(figsize=(16, 4))
    axis.plot(
        result.times / 60, line, color="tab:blue", linewidth=1, label="1 s average (nothing masked)"
    )
    colours = {"moved": "tab:red", "returned": "tab:green"}
    seen: set[str] = set()
    for e in result.events:
        axis.axvspan(
            e.earliest / 60,
            e.latest / 60,
            color=colours.get(e.classification, "tab:orange"),
            alpha=0.4,
            linewidth=0,
            label=None if e.classification in seen else f"{e.classification} event",
        )
        seen.add(e.classification)
    axis.set_ylim(0, 2)
    axis.set_xlabel("minutes")
    axis.set_ylabel(f"motion (% of pixels changed by > {PIXEL_THRESHOLD})")
    axis.legend(loc="upper right")
    out = args.out or Path(f"{args.video.stem}.drift.png")
    figure.tight_layout()
    figure.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
