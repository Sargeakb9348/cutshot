"""Experiment: does a plain motion-energy line show where the rallies are?

Run with:  uv run --group experiments python experiments/motion_plot.py FILE.mp4 [--audio]

For every frame it measures how much of the picture changed since the previous frame, smooths
that a little, and saves a plot (FILE.motion.png in the current folder unless --out is given).
Rallies should look like long bursts, dead time like lulls. Frames where the whole picture
shifts (a bumped camera) are shaded red and left out of the line. Nothing here is product
code: the thresholds are guesses tuned by eye, and there are no rally decisions.
"""

import argparse
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw straight to a file; no window needed (works in WSL too)
import matplotlib.pyplot as plt  # noqa: E402  (must come after matplotlib.use)
import numpy as np  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

from cutshot.media import audio_blocks, probe, video_frames  # noqa: E402

ANALYSIS_WIDTH = 160  # pixels wide; small frames are fast and average away camera grain
SMOOTH_SECONDS = 1.0
# A pixel counts as "changed" if its grey level moved by more than this (0-255). Grain stays
# below it; a player's body against the floor or wall does not.
PIXEL_THRESHOLD = 12
# Mean pixel change above this means the whole picture moved: a bumped camera, not a player.
# The quiet baseline on Kyle's Action 4 footage is about 0.3; bumps reach 10 or more.
CAMERA_BUMP_MEAN = 0.5
# Bump test B: cut the picture into GRID_COLUMNS x GRID_ROWS cells. A cell is "active" if its
# own mean pixel change exceeds CELL_ACTIVE_MEAN. A walker lights up a few cells; a bumped
# camera lights up nearly all of them. Both numbers are first guesses, to be tuned on data.
GRID_COLUMNS = 8
GRID_ROWS = 6
CELL_ACTIVE_MEAN = 1.0
# Share of cells that must be active before the frame counts as a camera bump.
BUMP_CELL_FRACTION = 0.8


@dataclass
class MotionSeries:
    """Per-frame measurements, all lists the same length (one entry per frame after the first).

    A dataclass is Python's version of a Java record/POJO: it generates the constructor,
    `toString` and `equals` from the field list. Unlike a record it is mutable by default.
    """

    times: list[Fraction]
    changed: list[float]  # percent of pixels changed by more than PIXEL_THRESHOLD
    means: list[float]  # mean pixel change over the whole frame
    active_cells: list[float]  # share (0-1) of grid cells whose own mean change is high


def active_cell_fraction(difference: NDArray[np.int16]) -> float:
    """Share of grid cells whose mean change exceeds CELL_ACTIVE_MEAN."""
    height, width = difference.shape
    cell_h, cell_w = height // GRID_ROWS, width // GRID_COLUMNS
    # Crop the few leftover rows/columns so the picture divides evenly into cells.
    cropped = difference[: cell_h * GRID_ROWS, : cell_w * GRID_COLUMNS]
    # Reshape (rows*cell_h, cols*cell_w) -> (rows, cell_h, cols, cell_w), then average over the
    # two cell axes (1 and 3). Result: one mean per cell, shape (rows, cols).
    cell_means = cropped.reshape(GRID_ROWS, cell_h, GRID_COLUMNS, cell_w).mean(axis=(1, 3))
    return float((cell_means > CELL_ACTIVE_MEAN).mean())


def motion_series(path: Path) -> MotionSeries:
    """Measure every frame against the one before it.

    The percentage is the robust motion signal: a handful of moving players changes a few
    percent of the pixels however still the rest is. The mean is only used to spot camera bumps.
    """
    series = MotionSeries([], [], [], [])
    previous: NDArray[np.int16] | None = None
    for frame in video_frames(path, width=ANALYSIS_WIDTH):
        # Pixels are uint8 (0-255). Subtracting two of them would wrap around (3 - 5 = 254),
        # like unsigned math in C, so widen to int16 first. (Java's byte is signed, so there
        # you widen with `& 0xFF`; same idea, opposite starting problem.)
        current = frame.pixels.astype(np.int16)
        if previous is not None:
            # No loop over pixels: numpy applies abs/subtract/mean to the whole array at once
            # (vectorised), which is far faster than a Python for-loop.
            difference = np.abs(current - previous)
            # `difference > N` is an array of True/False; the mean of booleans is the fraction
            # that are True (True counts as 1), so this is "share of pixels that changed".
            series.changed.append(float((difference > PIXEL_THRESHOLD).mean() * 100))
            series.means.append(float(difference.mean()))
            series.active_cells.append(active_cell_fraction(difference))
            series.times.append(frame.time)
        previous = current
    return series


def smooth(
    values: NDArray[np.float64], times: list[Fraction], seconds: float
) -> NDArray[np.float64]:
    """Moving average over about `seconds`, sized from the median frame spacing.

    NaN entries (camera-bump frames) are skipped: each average uses only the samples that
    exist, and a window holding none gives NaN, which the plot draws as a gap.

    Counting frames is fine for a plot; real detection must work from timestamps (variable
    frame rate files would make a frame count a wrong amount of time).
    """
    if len(times) < 2:
        return values.copy()
    spacing = float(np.median(np.diff([float(t) for t in times])))
    # Never wider than the data: np.convolve(mode="same") returns the longer of its two inputs.
    size = min(len(values), max(1, round(seconds / spacing)))
    kernel = np.ones(size)
    valid = ~np.isnan(values)
    # Dividing the windowed sum by the windowed count of real samples averages only those, so
    # neither the ends of the file nor bump gaps drag the line toward 0 (a false "lull").
    total = np.convolve(np.where(valid, values, 0.0), kernel, mode="same")
    count = np.convolve(valid.astype(np.float64), kernel, mode="same")
    # errstate silences numpy's divide-by-zero warning; empty windows are meant to be NaN.
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def audio_loudness(path: Path, window: float = 0.5) -> tuple[list[float], list[float]]:
    """RMS loudness of each run of at least `window` seconds, with the time each run starts.

    Rough, for a plot only: a run is closed by counting samples (so it can be up to one block
    longer than `window`, and a timestamp gap would stretch it), only its start uses the block
    timestamp, and a trailing partial run is dropped. Real analysis must window by timestamp.
    """
    audio = probe(path).audio
    if audio is None:
        return [], []
    per_window = int(audio.sample_rate * window)
    starts: list[float] = []
    loudness: list[float] = []
    pending: list[NDArray[np.float32]] = []
    pending_count = 0
    window_start: float | None = None
    for block in audio_blocks(path):
        if window_start is None:
            window_start = float(block.time)
        pending.append(block.samples)
        pending_count += len(block.samples)
        if pending_count >= per_window:
            joined = np.concatenate(pending)
            starts.append(window_start)
            loudness.append(float(np.sqrt(np.mean(joined**2))))
            pending, pending_count, window_start = [], 0, None
    return starts, loudness


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, help="PNG to write (default: <video name>.motion.png)")
    parser.add_argument("--audio", action="store_true", help="also draw audio loudness")
    args = parser.parse_args()

    series = motion_series(args.video)
    times, changed = series.times, series.changed
    if not times:
        raise SystemExit("Fewer than two video frames: nothing to plot.")
    minutes = np.array([float(t) / 60 for t in times])
    old_bump = np.array(series.means) > CAMERA_BUMP_MEAN  # the old mean test, for comparison
    bump = np.array(series.active_cells) >= BUMP_CELL_FRACTION  # test B: grid spread
    # Boolean-mask assignment: set every frame where `bump` is True to NaN ("not a number"),
    # which matplotlib draws as a gap.
    values = np.array(changed)
    values[bump] = np.nan
    smoothed = smooth(values, times, SMOOTH_SECONDS)

    figure, axis = plt.subplots(figsize=(16, 4))
    axis.plot(minutes, values, color="lightgray", linewidth=0.5, label="per frame")
    axis.plot(
        minutes, smoothed, color="tab:blue", linewidth=1, label=f"{SMOOTH_SECONDS:g} s average"
    )
    axis.set_xlabel("minutes")
    axis.set_ylabel(f"motion (% of pixels changed by > {PIXEL_THRESHOLD})")
    # Shade each camera-bump frame; neighbouring frames merge into one band.
    axis.fill_between(
        minutes,
        0,
        1,
        where=bump,
        color="tab:red",
        alpha=0.3,
        linewidth=0,
        transform=axis.get_xaxis_transform(),
        label=f"camera bump (>= {BUMP_CELL_FRACTION:.0%} of cells active)",
    )
    # Frames the old mean test flagged but the grid test did not: the walkers it wrongly caught.
    axis.fill_between(
        minutes,
        0,
        1,
        where=old_bump & ~bump,
        color="tab:green",
        alpha=0.4,
        linewidth=0,
        transform=axis.get_xaxis_transform(),
        label="old mean test only (walker?)",
    )
    if args.audio:
        starts, loudness = audio_loudness(args.video)
        if loudness:
            loud_axis = axis.twinx()  # second y-axis sharing the same time axis
            loud_axis.plot([s / 60 for s in starts], loudness, color="tab:orange", linewidth=0.7)
            loud_axis.set_ylabel("audio loudness (RMS)")
            # A legend only lists its own axis, so add an empty, labelled stand-in line.
            axis.plot([], [], color="tab:orange", label="audio loudness")
    axis.legend(loc="upper right")
    out = args.out or Path(f"{args.video.stem}.motion.png")
    figure.tight_layout()
    figure.savefig(out, dpi=120)
    print(
        f"{len(values)} frames analysed, {int(bump.sum())} flagged as camera bumps "
        f"({int(old_bump.sum())} by the old mean test); wrote {out}"
    )


if __name__ == "__main__":
    main()
