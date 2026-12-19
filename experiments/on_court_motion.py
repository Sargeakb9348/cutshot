"""Experiment 08: split motion into on-court, near-lens and ignored, using rules only.

Pictures 0.1 s apart are compared at 640 px wide. A pixel "moves" if it changes by clearly more
than this file's own noise. The picture is divided into small square cells, cells with enough
moving pixels are "active", and touching active cells form a blob:

  - a blob taller than NEAR_LENS_HEIGHT of the picture is someone close to the camera,
  - every other blob is far motion, and counts as on-court if it is inside the court area,
  - motion too thin to activate a cell is ignored as flicker.

Nothing here is trained. The hand-marked rallies are never read by this module; the comparison
with them is in on_court_check.py.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

NOISE_MULTIPLE = 4.0  # a pixel moves if it changes by this many times the file's noise...
MIN_PIXEL_CHANGE = 8.0  # ...and by at least this much (of 255), for very clean footage
ROWS, COLUMNS = 18, 32  # square cells on a 16:9 picture
CELL_ACTIVE = 0.05  # share of a cell's pixels that must move for the cell to be active
NEAR_LENS_HEIGHT = 0.5  # a blob at least this share of the picture height is near the lens


@dataclass(frozen=True)
class Box:
    """A rectangle in the picture, as shares of its width and height (0 to 1), so it does not
    depend on the resolution."""

    left: float
    top: float
    right: float
    bottom: float

    def cells(self) -> tuple[slice, slice]:
        """The grid rows and columns whose centers lie inside the box."""
        rows = [r for r in range(ROWS) if self.top <= (r + 0.5) / ROWS < self.bottom]
        columns = [c for c in range(COLUMNS) if self.left <= (c + 0.5) / COLUMNS < self.right]
        return slice(rows[0], rows[-1] + 1), slice(columns[0], columns[-1] + 1)


# eq=False because numpy arrays cannot be compared with == to get one yes/no answer.
@dataclass(frozen=True, eq=False)
class SplitMotion:
    """Both arrays are steps x ROWS x COLUMNS: the share of each cell's pixels that moved."""

    far: NDArray[np.float32]
    near: NDArray[np.float32]


def halve(pictures: NDArray[np.uint8]) -> NDArray[np.uint8]:
    """Half the width and height, each new pixel the average of four."""
    height, width = pictures.shape[1] // 2 * 2, pictures.shape[2] // 2 * 2
    blocks = pictures[:, :height, :width].reshape(len(pictures), height // 2, 2, width // 2, 2)
    return blocks.mean(axis=(2, 4)).round().astype(np.uint8)


def pixel_threshold(pictures: NDArray[np.uint8]) -> float:
    """How big a change counts as movement in this file. Most of the picture is still at any
    moment, so the typical change between two pictures is mostly camera noise."""
    picks = np.linspace(0, len(pictures) - 2, 200).astype(int)
    changes = [
        np.abs(pictures[i + 1].astype(np.int16) - pictures[i].astype(np.int16)).mean()
        for i in picks
    ]
    # The median over time ignores the moments when the camera or a near person moves.
    return max(MIN_PIXEL_CHANGE, NOISE_MULTIPLE * float(np.median(changes)))


def moving_share(
    pictures: NDArray[np.uint8], threshold: float, halved: bool = False
) -> NDArray[np.float32]:
    """For each pair of neighboring pictures, the share of moving pixels in every cell."""
    result = np.zeros((len(pictures) - 1, ROWS, COLUMNS), dtype=np.float32)
    chunk = 200  # work through the file in pieces, so it never has to fit in memory
    for start in range(0, len(pictures) - 1, chunk):
        piece = np.asarray(pictures[start : start + chunk + 1])
        if halved:
            piece = halve(piece)
        moved = np.abs(np.diff(piece.astype(np.int16), axis=0)) > threshold
        count, height, width = moved.shape
        cell_h, cell_w = height // ROWS, width // COLUMNS
        tiles = moved[:, : cell_h * ROWS, : cell_w * COLUMNS]
        tiles = tiles.reshape(count, ROWS, cell_h, COLUMNS, cell_w)
        result[start : start + count] = tiles.mean(axis=(2, 4))
    return result


def blobs(active: NDArray[np.bool_]) -> list[list[tuple[int, int]]]:
    """Groups of active cells that touch, including diagonally. A plain flood fill."""
    waiting = {(int(r), int(c)) for r, c in np.argwhere(active)}
    groups: list[list[tuple[int, int]]] = []
    while waiting:
        group = [waiting.pop()]
        for row, column in group:  # the list grows while we walk it, which visits new cells too
            for r in (row - 1, row, row + 1):
                for c in (column - 1, column, column + 1):
                    if (r, c) in waiting:
                        waiting.remove((r, c))
                        group.append((r, c))
        groups.append(group)
    return groups


def split(share: NDArray[np.float32]) -> SplitMotion:
    """Sort each step's active cells into far and near blobs. Inactive cells count as neither."""
    far, near = np.zeros_like(share), np.zeros_like(share)
    for step, cells in enumerate(share):
        for group in blobs(cells >= CELL_ACTIVE):
            rows = [r for r, _ in group]
            height = (max(rows) - min(rows) + 1) / ROWS
            target = near if height >= NEAR_LENS_HEIGHT else far
            for r, c in group:
                target[step, r, c] = cells[r, c]
    return SplitMotion(far, near)


def per_second(
    values: NDArray[np.floating], times: NDArray[np.float64], seconds: int
) -> NDArray[np.float64]:
    """Average a per-step signal over each whole second. `times` are the steps' start times."""
    index = times.astype(int)
    inside = index < seconds
    total = np.bincount(index[inside], weights=values[inside], minlength=seconds)
    count = np.bincount(index[inside], minlength=seconds)
    return total / np.maximum(count, 1)


def smooth(signal: NDArray[np.float64], seconds: int) -> NDArray[np.float64]:
    """Centered moving average over an odd number of seconds."""
    half = seconds // 2
    padded = np.pad(signal, half, mode="edge")
    return np.convolve(padded, np.ones(seconds) / seconds, mode="valid")
