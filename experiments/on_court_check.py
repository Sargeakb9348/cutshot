"""Experiment 08: does motion on the court itself follow the hand-marked rallies?

Run with:  python experiments/on_court_check.py FILE.mp4 LABELS.csv

Splits motion with the rules in on_court_motion.py, then asks how often a rally second has more
motion than a dead second (`rank_score`: 50 % is a coin flip). Two questions, kept apart:

  1. Is the signal there? Measured inside a court box placed by eye on a video frame.
  2. Can the tool find the court itself? Measured inside an area found from the motion alone.

PASS_MARK was written down before the first score was computed, and every variant is printed.
The first run takes a few minutes to decode the video; later runs use experiments/cache/.
Writes <video name>.court.png and <video name>.oncourt.png in the current folder.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from label_check import per_second_signals  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from numpy.typing import NDArray  # noqa: E402
from on_court_motion import (  # noqa: E402
    COLUMNS,
    ROWS,
    Box,
    blobs,
    moving_share,
    per_second,
    pixel_threshold,
    smooth,
    split,
)
from rally_labels import load_rallies  # noqa: E402
from rally_score import clock, rally_span, rank_score  # noqa: E402
from sampled_frames import CACHE, load_samples  # noqa: E402

PASS_MARK = 0.80
SMOOTH_SECONDS = (1, 3, 5)  # 3 is the one the pass mark applies to
# Placed by eye on this file's frames at 2:38 and 14:10 (the second with the motion map drawn
# over it), not from the labels. The tripod fell at
# 12:25 and was put back pointing slightly higher, so the court sits lower afterwards.
COURT_BEFORE_FALL = Box(0.34, 0.42, 0.70, 0.66)
COURT_AFTER_FALL = Box(0.34, 0.465, 0.70, 0.705)
FALL = 755.0
COURT_ACTIVITY = 1 / 3  # a cell is court if active this often, compared with the busiest cell
SHORTEST_VIEW = 30  # seconds; a shorter stretch between camera moves is too little to judge


def coarse_motion(video: Path) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Experiment 07's 8 x 6 motion grid and camera-move seconds, kept in the cache."""
    CACHE.mkdir(exist_ok=True)
    file = CACHE / f"{video.stem}.grid160.npz"
    if not file.exists():
        grid, camera = per_second_signals(video)
        np.savez(file, grid=grid, camera=camera)
    data = np.load(file)
    return data["grid"], data["camera"]


def steady_views(camera: NDArray[np.bool_]) -> list[tuple[int, int]]:
    """Stretches (first second, last second + 1) between camera moves. Each is treated as a new
    camera position, because the court may sit somewhere else afterwards."""
    edges = np.flatnonzero(np.diff(np.r_[True, camera, True].astype(int)))
    pairs = zip(edges[::2], edges[1::2], strict=True)
    return [(int(a), int(b)) for a, b in pairs if b - a >= SHORTEST_VIEW]


def find_court(active: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Guess the filmed court from motion alone: the busy area nearest the picture's middle.

    `active` is steps x ROWS x COLUMNS. Assumes people point the camera at their own game."""
    often = active.mean(axis=0)
    areas = blobs(often >= COURT_ACTIVITY * often.max())
    middle = (COLUMNS - 1) / 2

    def distance(area: list[tuple[int, int]]) -> float:
        weights = [often[cell] for cell in area]
        return abs(float(np.average([c for _, c in area], weights=weights)) - middle)

    real = [area for area in areas if len(area) >= 4]  # a lone busy cell is not a court
    court = np.zeros((ROWS, COLUMNS), dtype=bool)
    for cell in min(real, key=distance):
        court[cell] = True
    return court


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()

    grid, camera = coarse_motion(args.video)
    seconds = len(grid)
    rallies = load_rallies(args.labels)
    in_rally = np.zeros(seconds, dtype=bool)
    for rally in rallies:
        span = rally_span(rally)
        in_rally[int(span.start) : int(span.end)] = True
    steady = ~camera

    samples = load_samples(args.video)
    times = samples.times[:-1]
    after_fall = times >= FALL

    def in_boxes(cells: NDArray[np.float32]) -> NDArray[np.float64]:
        before = cells[:, *COURT_BEFORE_FALL.cells()].mean(axis=(1, 2))
        after = cells[:, *COURT_AFTER_FALL.cells()].mean(axis=(1, 2))
        return np.where(after_fall, after, before)

    signals: dict[str, NDArray[np.float64]] = {
        "07: whole picture, 160 px": grid.mean(axis=(1, 2)),
        "07: middle cells, 160 px": grid[:, 1:4, 2:6].mean(axis=(1, 2)),
    }
    for halved, width in ((True, 320), (False, 640)):
        threshold = pixel_threshold(samples.pictures)
        motion = split(moving_share(samples.pictures, threshold, halved))
        both = motion.far + motion.near
        signals[f"court box, {width} px, all motion"] = per_second(in_boxes(both), times, seconds)
        signals[f"court box, {width} px, far only"] = per_second(
            in_boxes(motion.far), times, seconds
        )

    # `motion` is now the 640 px one. Find the court without help, once per camera position.
    courts: list[tuple[int, int, NDArray[np.bool_]]] = []
    found = np.zeros(len(times))
    for first, last in steady_views(camera):
        steps = (times >= first) & (times < last)
        court = find_court(motion.far[steps] > 0)
        courts.append((first, last, court))
        found[steps] = motion.far[steps][:, court].mean(axis=1)
    signals["found court, 640 px, far only"] = per_second(found, times, seconds)

    print(f"{len(rallies)} rallies; {camera.sum()} s near camera moves left out")
    print("how often a rally second ranks above a dead one, smoothed over 1, 3 and 5 s:")
    for name, signal in signals.items():
        ranks = [rank_score(smooth(signal, s)[steady], in_rally[steady]) for s in SMOOTH_SECONDS]
        verdict = "PASS" if ranks[1] >= PASS_MARK else ""
        print(f"  {name:34}" + "".join(f"{r:7.0%}" for r in ranks) + f"  {verdict}")

    # Picture 1: the court box and the found court, on a frame from each camera position.
    stem = args.video.stem
    figure, axes = plt.subplots(1, len(courts), figsize=(9 * len(courts), 5.4), squeeze=False)
    for axis, (first, last, court) in zip(axes[0], courts, strict=True):
        second = (first + last) // 2
        step = int(np.searchsorted(samples.times, second))
        axis.imshow(samples.pictures[step], cmap="gray", extent=(0, 1, 1, 0), aspect="auto")
        for r, c in np.argwhere(court):
            axis.add_patch(
                Rectangle(
                    (c / COLUMNS, r / ROWS),
                    1 / COLUMNS,
                    1 / ROWS,
                    color="tab:orange",
                    alpha=0.3,
                    lw=0,
                )
            )
        box = COURT_AFTER_FALL if second >= FALL else COURT_BEFORE_FALL
        axis.add_patch(
            Rectangle(
                (box.left, box.top),
                box.right - box.left,
                box.bottom - box.top,
                fill=False,
                edgecolor="cyan",
                lw=2,
            )
        )
        axis.set_title(f"{clock(first)} to {clock(last)} (frame at {clock(second)})")
        axis.axis("off")
    figure.suptitle("Court placed by eye (blue outline) and court found from motion (orange)")
    figure.tight_layout()
    figure.savefig(f"{stem}.court.png", dpi=90)

    # Picture 2: on-court motion over the whole file, with the marked rallies.
    best = smooth(signals["court box, 640 px, far only"], 3)
    near = per_second(motion.near.mean(axis=(1, 2)), times, seconds)
    rows = 4
    figure, axes = plt.subplots(rows, 1, figsize=(17, 11))
    length = int(np.ceil(seconds / rows))
    for row, axis in enumerate(axes):
        low, high = row * length, min((row + 1) * length, seconds)
        axis.plot(
            range(low, high),
            best[low:high] * 100,
            color="tab:blue",
            lw=1.2,
            label="on-court motion (3 s)",
        )
        axis.plot(
            range(low, high),
            np.minimum(near[low:high] * 100, 12),
            color="tab:red",
            lw=0.8,
            alpha=0.7,
            label="near-lens motion",
        )
        for rally in rallies:
            if low <= rally.start < high:
                axis.axvspan(rally.start, rally.end + 1, color="tab:green", alpha=0.3, lw=0)
        ticks = range(low - low % 20 + 20, high, 20)
        axis.set_xticks(list(ticks), [clock(t) for t in ticks], fontsize=8)
        axis.set_xlim(low, low + length)
        axis.set_ylim(0, 12)
        axis.set_ylabel("% of area moving")
    axes[0].legend(loc="upper right")
    figure.suptitle("Marked rallies (green) over on-court and near-lens motion")
    figure.tight_layout()
    figure.savefig(f"{stem}.oncourt.png", dpi=90)
    print(f"wrote {stem}.court.png and {stem}.oncourt.png")


if __name__ == "__main__":
    main()
