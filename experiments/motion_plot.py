"""Experiment: does a plain motion-energy line show where the rallies are?

Run with:  uv run --group experiments python experiments/motion_plot.py FILE.mp4 [--audio]

For every frame it measures how much the picture changed since the previous frame, smooths
that a little, and saves a plot (FILE.motion.png in the current folder unless --out is given).
Rallies should look like long bursts, dead time like lulls. Nothing here is product code: no
thresholds, no rally decisions, just a picture to look at.
"""

import argparse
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


def motion_series(path: Path) -> tuple[list[Fraction], list[float]]:
    """Return (frame times, motion value) for every frame after the first."""
    times: list[Fraction] = []
    values: list[float] = []
    previous: NDArray[np.int16] | None = None
    for frame in video_frames(path, width=ANALYSIS_WIDTH):
        # Pixels are uint8 (0-255). Subtracting two of them would wrap around (3 - 5 = 254),
        # like unsigned math in C, so widen to int16 first. (Java's byte is signed, so there
        # you widen with `& 0xFF`; same idea, opposite starting problem.)
        current = frame.pixels.astype(np.int16)
        if previous is not None:
            # No loop over pixels: numpy applies abs/subtract/mean to the whole array at once
            # (vectorised), which is far faster than a Python for-loop.
            values.append(float(np.abs(current - previous).mean()))
            times.append(frame.time)
        previous = current
    return times, values


def smooth(values: list[float], times: list[Fraction], seconds: float) -> NDArray[np.float64]:
    """Moving average over about `seconds`, sized from the median frame spacing.

    Counting frames is fine for a plot; real detection must work from timestamps (variable
    frame rate files would make a frame count a wrong amount of time).
    """
    if len(times) < 2:
        return np.array(values, dtype=np.float64)
    spacing = float(np.median(np.diff([float(t) for t in times])))
    # Never wider than the data: np.convolve(mode="same") returns the longer of its two inputs.
    size = min(len(values), max(1, round(seconds / spacing)))
    kernel = np.ones(size)
    # Dividing by the sum of the same kernel run over all-ones input averages only the samples
    # that exist, so the first and last half-window do not sag toward 0 (a false "lull").
    total = np.convolve(values, kernel, mode="same")
    count = np.convolve(np.ones(len(values)), kernel, mode="same")
    return total / count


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

    times, values = motion_series(args.video)
    if not times:
        raise SystemExit("Fewer than two video frames: nothing to plot.")
    minutes = [float(t) / 60 for t in times]
    smoothed = smooth(values, times, SMOOTH_SECONDS)

    figure, axis = plt.subplots(figsize=(16, 4))
    axis.plot(minutes, values, color="lightgray", linewidth=0.5, label="per frame")
    axis.plot(
        minutes, smoothed, color="tab:blue", linewidth=1, label=f"{SMOOTH_SECONDS:g} s average"
    )
    axis.set_xlabel("minutes")
    axis.set_ylabel("motion (mean pixel change)")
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
    print(f"{len(values)} frames analysed; wrote {out}")


if __name__ == "__main__":
    main()
