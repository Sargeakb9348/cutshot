"""Load hand-marked rallies from a CSV in experiments/labels/.

The file has a header line `start,end,note` and one line per rally. Times are hh:mm:ss, counted
from the first frame of the video (not the camera's timecode). The note is free text and may
hold tags such as `net`, `walker`, `wobble`, `replay` or `unsure`.
"""

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rally:
    start: float  # seconds from the start of the file
    end: float
    note: str


def parse_clock(text: str) -> float:
    """'00:02:09' -> 129.0. Also accepts 'mm:ss' and a fractional last part ('00:02:09.5')."""
    seconds = 0.0
    for part in text.strip().split(":"):
        seconds = seconds * 60 + float(part)
    return seconds


def load_rallies(path: Path) -> list[Rally]:
    """Read the rallies, skipping (with a printed warning) any row whose end is not after its
    start. `skipinitialspace` lets the header and rows have a space after each comma."""
    rallies: list[Rally] = []
    with open(path, newline="") as file:
        reader = csv.reader(file, skipinitialspace=True)
        next(reader)  # header
        for number, row in enumerate(reader, start=1):
            if not row or not row[0].strip():
                continue
            start, end = parse_clock(row[0]), parse_clock(row[1])
            note = row[2].strip() if len(row) > 2 else ""
            if end <= start:
                print(f"warning: row {number} of {path.name} ends at or before its start; skipped")
                continue
            rallies.append(Rally(start, end, note))
    return rallies
