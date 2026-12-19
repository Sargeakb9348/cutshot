"""Experiment 07: compare hand-marked rallies with the motion and audio signals.

Run with:  python experiments/label_check.py FILE.mp4 LABELS.csv [--frames 122,132,143]

Asks, for one file with known rallies: which signal actually differs between "rally in
progress" and everything else? It measures, per second:
  - whole-frame motion (as in experiments 02 to 06),
  - motion in each cell of an 8 x 6 grid,
  - audio loudness,
and correlates each with a 0/1 "rally" marker built from the labels. Seconds around camera moves
are left out, because a fall changes every cell at once and swamps everything else.

Writes <video name>.labels.png (marked rallies over the motion line, two stretches),
<video name>.regions.png (a correlation map) and, with --frames, <video name>.frames.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from motion_plot import (  # noqa: E402
    ANALYSIS_WIDTH,
    BUMP_CELL_FRACTION,
    GRID_COLUMNS,
    GRID_ROWS,
    PIXEL_THRESHOLD,
    audio_loudness,
)
from numpy.typing import NDArray  # noqa: E402
from rally_labels import load_rallies  # noqa: E402

from cutshot.media import video_frames  # noqa: E402

CAMERA_MARGIN = 3  # seconds left out on each side of a second that contains a camera move


def per_second_signals(video: Path) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Per-cell motion (percent of pixels changed) for every whole second of the file, plus a
    flag for each second that holds a camera move (any frame with 80 % of cells active)."""
    cells: dict[int, list[NDArray[np.float64]]] = {}
    bumped: set[int] = set()
    previous: NDArray[np.int16] | None = None
    for frame in video_frames(video, width=ANALYSIS_WIDTH):
        current = frame.pixels.astype(np.int16)
        if previous is not None:
            difference = np.abs(current - previous)
            height, width = difference.shape
            cell_h, cell_w = height // GRID_ROWS, width // GRID_COLUMNS
            cropped = difference[: cell_h * GRID_ROWS, : cell_w * GRID_COLUMNS]
            tiles = cropped.reshape(GRID_ROWS, cell_h, GRID_COLUMNS, cell_w)
            motion = (tiles > PIXEL_THRESHOLD).mean(axis=(1, 3)) * 100
            second = int(frame.time)
            cells.setdefault(second, []).append(motion)
            if (tiles.mean(axis=(1, 3)) > 1.0).mean() >= BUMP_CELL_FRACTION:
                bumped.add(second)
        previous = current
    seconds = max(cells) + 1
    grid = np.zeros((seconds, GRID_ROWS, GRID_COLUMNS))
    for second, frames in cells.items():
        grid[second] = np.mean(frames, axis=0)
    camera = np.zeros(seconds, dtype=bool)
    for second in bumped:
        camera[max(0, second - CAMERA_MARGIN) : second + CAMERA_MARGIN + 1] = True
    return grid, camera


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("--frames", help="comma-separated seconds to save pictures of")
    args = parser.parse_args()

    rallies = load_rallies(args.labels)
    grid, camera = per_second_signals(args.video)
    seconds = len(grid)
    in_rally = np.zeros(seconds, dtype=bool)
    for rally in rallies:
        in_rally[int(rally.start) : int(rally.end) + 1] = True
    keep = ~camera
    whole = grid.mean(axis=(1, 2))

    starts, loudness = audio_loudness(args.video, window=1.0)
    audio = np.zeros(seconds)
    for start, value in zip(starts, loudness, strict=True):
        if int(start) < seconds:
            audio[int(start)] = value

    def correlation(signal: NDArray[np.float64]) -> float:
        return float(np.corrcoef(in_rally[keep], signal[keep])[0, 1])

    print(f"{len(rallies)} rallies, {in_rally.mean():.0%} of the file; {camera.sum()} s excluded")
    print(f"whole-frame motion: correlation {correlation(whole):+.3f}")
    print(f"audio loudness:     correlation {correlation(audio):+.3f}")
    cell_corr = np.array(
        [[correlation(grid[:, i, j]) for j in range(GRID_COLUMNS)] for i in range(GRID_ROWS)]
    )
    np.set_printoptions(precision=2, suppress=True, linewidth=140)
    print("per-cell correlation (rows top to bottom):")
    print(cell_corr)

    stem = args.video.stem
    # Picture 1: marked rallies over the whole-frame motion line, two stretches.
    figure, axes = plt.subplots(2, 1, figsize=(16, 7))
    for axis, (low, high) in zip(axes, [(100, 300), (600, 800)], strict=True):
        axis.plot(np.arange(low, min(high, seconds)), whole[low:high], color="tab:blue", lw=1)
        for rally in rallies:
            if low <= rally.start < high:
                axis.axvspan(rally.start, rally.end, color="tab:green", alpha=0.35, lw=0)
        axis.set_ylim(0, 1)
        axis.set_ylabel("% pixels changed (1 s)")
    axes[1].set_xlabel("seconds from start of file")
    figure.suptitle("Marked rallies (green) over whole-frame motion")
    figure.tight_layout()
    figure.savefig(f"{stem}.labels.png", dpi=100)

    # Picture 2: where in the picture does motion go with the rallies?
    figure, axis = plt.subplots(figsize=(7, 4.5))
    shown = axis.imshow(cell_corr, cmap="RdBu_r", vmin=-0.3, vmax=0.3)
    for i in range(GRID_ROWS):
        for j in range(GRID_COLUMNS):
            axis.text(j, i, f"{cell_corr[i, j]:+.2f}", ha="center", va="center", fontsize=8)
    axis.set_title("Correlation of each region's motion with a rally in progress")
    axis.set_xticks([])
    axis.set_yticks([])
    figure.colorbar(shown)
    figure.tight_layout()
    figure.savefig(f"{stem}.regions.png", dpi=100)

    if args.frames:
        wanted = sorted(float(x) for x in args.frames.split(","))
        found: dict[float, NDArray[np.uint8]] = {}
        for frame in video_frames(args.video, width=800):
            for second in wanted:
                if second not in found and float(frame.time) >= second:
                    found[second] = frame.pixels.copy()
            if len(found) == len(wanted):
                break
        figure, axes = plt.subplots(1, len(found), figsize=(7 * len(found), 4.5), squeeze=False)
        for axis, (second, pixels) in zip(axes[0], found.items(), strict=True):
            axis.imshow(pixels, cmap="gray")
            marked = "inside a marked rally" if in_rally[int(second)] else "not in a marked rally"
            axis.set_title(f"{second:.0f} s: {marked}")
            axis.axis("off")
        figure.tight_layout()
        figure.savefig(f"{stem}.frames.png", dpi=80)
    print("wrote pictures next to the current folder")


if __name__ == "__main__":
    main()
