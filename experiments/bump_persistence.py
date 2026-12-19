"""Experiment 04: tell a real camera move from a wobble by persistence and a view check.

Run with:  python experiments/bump_persistence.py FILE.mp4 [--out PNG]

Takes the grid-spread bump flag from experiment 03 and adds the two checks of point D:
  1. Persistence: nearby flagged frames are merged into one event; an event with only a few
     flagged frames is a blip, not a camera move.
  2. Return: compare the picture just before the event with the picture just after it. A
     wobble or a passer-by leaves the view as it was; a bump or a knocked-over tripod does not.

Nothing here removes footage (decision 3 in EXPERIMENTS.md): every event only receives a
classification, and the plot keeps the motion line for all frames. Thresholds are guesses
tuned by eye.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from motion_plot import (  # noqa: E402  (sibling script; its folder is on sys.path when run)
    ANALYSIS_WIDTH,
    BUMP_CELL_FRACTION,
    PIXEL_THRESHOLD,
    active_cell_fraction,
    smooth,
)
from numpy.typing import NDArray  # noqa: E402

from cutshot.media import video_frames  # noqa: E402

# Flagged frames closer than this belong to the same event. 1.0 split one knock-over in two.
MERGE_SECONDS = 5.0
MIN_FLAGGED_FRAMES = 6  # about 0.1 s at 60 fps; fewer flagged frames is a blip
# Windows for the before/after pictures, in seconds from the event's first/last flagged frame.
# The gap skips frames that are still shaking.
BEFORE_WINDOW = (-2.0, -0.2)
AFTER_WINDOW = (0.5, 2.5)
# The view "moved" if the before/after pictures differ by more than this mean pixel change.
# A first guess; see the result table before trusting it.
VIEW_MOVED_MEAN = 2.0


@dataclass
class Event:
    first: int  # index of the first flagged frame
    last: int  # index of the last flagged frame
    flagged: int  # how many frames in between were flagged
    view_change: float | None = None  # mean change between before and after pictures
    view_cells: float | None = None  # share of grid cells that differ between them


def find_events(
    flagged: NDArray[np.bool_], times: NDArray[np.float64], merge_seconds: float
) -> list[Event]:
    """Merge flagged frames that are within MERGE_SECONDS of each other into events."""
    events: list[Event] = []
    for i in np.flatnonzero(flagged):
        if events and times[i] - times[events[-1].last] <= merge_seconds:
            events[-1].last = int(i)
            events[-1].flagged += 1
        else:
            events.append(Event(int(i), int(i), 1))
    return events


def median_picture(
    frames: list[NDArray[np.uint8]], times: NDArray[np.float64], start: float, end: float
) -> NDArray[np.float64] | None:
    """Per-pixel median of the frames between two times, or None if the window has none.

    The median ignores a player who is in only some of the frames, so what is left is the
    background: exactly what shifts when the camera moves.
    """
    low, high = np.searchsorted(times, [start, end])
    if high - low < 5:  # too few frames, e.g. the window runs past either end of the file
        return None
    return np.median(np.stack(frames[low:high]), axis=0)


@dataclass
class Analysis:
    """Everything measured from one video, one entry per frame (the first has no predecessor)."""

    frames: list[NDArray[np.uint8]]
    time_list: list[Fraction]  # exact times
    times: NDArray[np.float64]  # the same, as floats, for searching and printing
    changed: list[float]  # percent of pixels changed since the previous frame
    events: list[Event]


def classify(e: Event) -> str:
    """Return the event's classification: "blip", "moved", "returned" or "unknown (file edge)"."""
    if e.flagged < MIN_FLAGGED_FRAMES:
        return "blip"
    if e.view_change is None:
        return "unknown (file edge)"
    return "moved" if e.view_change > VIEW_MOVED_MEAN else "returned"


def analyse(video: Path, merge_seconds: float = MERGE_SECONDS) -> Analysis:
    """Flag frames, merge them into events and measure each event's before/after view change."""
    # One pass: keep every small frame (about 14 KB each) so the before/after pictures can be
    # built later, and compute the same measurements as experiments 02 and 03.
    frames: list[NDArray[np.uint8]] = []
    time_list: list[Fraction] = []
    changed: list[float] = []
    cells: list[float] = [0.0]  # no difference exists for the first frame
    previous: NDArray[np.int16] | None = None
    for frame in video_frames(video, width=ANALYSIS_WIDTH):
        frames.append(frame.pixels)
        time_list.append(frame.time)
        current = frame.pixels.astype(np.int16)
        if previous is not None:
            difference = np.abs(current - previous)
            changed.append(float((difference > PIXEL_THRESHOLD).mean() * 100))
            cells.append(active_cell_fraction(difference))
        else:
            changed.append(0.0)
        previous = current
    times = np.array([float(t) for t in time_list])
    flagged = np.array(cells) >= BUMP_CELL_FRACTION

    events = find_events(flagged, times, merge_seconds)
    for e in events:
        before = median_picture(
            frames, times, times[e.first] + BEFORE_WINDOW[0], times[e.first] + BEFORE_WINDOW[1]
        )
        after = median_picture(
            frames, times, times[e.last] + AFTER_WINDOW[0], times[e.last] + AFTER_WINDOW[1]
        )
        if before is not None and after is not None:
            difference = np.abs(after - before).astype(np.float32)
            e.view_change = float(difference.mean())
            e.view_cells = active_cell_fraction(difference)  # type: ignore[arg-type]
    return Analysis(frames, time_list, times, changed, events)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, help="PNG to write (default: <video name>.events.png)")
    parser.add_argument("--merge-seconds", type=float, default=MERGE_SECONDS)
    args = parser.parse_args()

    result = analyse(args.video, args.merge_seconds)
    times, time_list, changed, events = (
        result.times,
        result.time_list,
        result.changed,
        result.events,
    )

    print("start_s  end_s  flagged  view_change  view_cells  classification")
    for e in events:
        vc = "      n/a" if e.view_change is None else f"{e.view_change:9.2f}"
        vcell = "   n/a" if e.view_cells is None else f"{e.view_cells:6.2f}"
        print(
            f"{times[e.first]:7.1f} {times[e.last]:6.1f} {e.flagged:7d}  {vc}   {vcell}"
            f"      {classify(e)}"
        )

    # Plot: the motion line is NOT masked (decision 3); events are shaded by classification.
    minutes = times / 60
    line = smooth(np.array(changed), time_list, 1.0)
    figure, axis = plt.subplots(figsize=(16, 4))
    axis.plot(minutes, line, color="tab:blue", linewidth=1, label="1 s average (nothing masked)")
    colours = {"moved": "tab:red", "returned": "tab:green", "blip": "tab:gray"}
    seen: set[str] = set()
    for e in events:
        kind = classify(e)
        colour = colours.get(kind, "tab:orange")
        label = None if kind in seen else f"{kind} event"
        seen.add(kind)
        axis.axvspan(
            times[e.first] / 60 - 0.01,
            times[e.last] / 60 + 0.01,
            color=colour,
            alpha=0.4,
            linewidth=0,
            label=label,
        )
    axis.set_ylim(0, 2)  # spikes during real bumps run higher; clipped so rallies stay visible
    axis.set_xlabel("minutes")
    axis.set_ylabel(f"motion (% of pixels changed by > {PIXEL_THRESHOLD})")
    axis.legend(loc="upper right")
    out = args.out or Path(f"{args.video.stem}.events.png")
    figure.tight_layout()
    figure.savefig(out, dpi=120)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
