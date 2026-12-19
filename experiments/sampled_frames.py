"""Save a small copy of a video's pictures once, so that experiments rerun in seconds.

Decoding a 16-minute file takes minutes, and every new idea would repeat it. This keeps one small
grayscale picture every 0.1 s in experiments/cache/ (not committed). Pictures are picked by their
own timestamps, never by counting frames, so a 30 fps, a 60 fps and a variable frame rate
file all give pictures the same time apart.
"""

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from cutshot.media import VideoFrame, video_frames

CACHE = Path(__file__).parent / "cache"
STEP = Fraction(1, 10)  # seconds between saved pictures
SAMPLE_WIDTH = 640


# eq=False because numpy arrays cannot be compared with == to get one yes/no answer.
@dataclass(frozen=True, eq=False)
class Samples:
    times: NDArray[np.float64]
    """When each picture is shown, in seconds from the start of the file."""
    pictures: NDArray[np.uint8]
    """Pictures x height x width, grayscale."""


def sample(video: Path, width: int = SAMPLE_WIDTH) -> Samples:
    """Decode the video and keep the picture nearest to every multiple of STEP."""
    times: list[float] = []
    pictures: list[NDArray[np.uint8]] = []
    previous: VideoFrame | None = None
    wanted = Fraction(0)
    for frame in video_frames(video, width=width):
        while frame.time >= wanted:
            nearest = frame
            if previous is not None and wanted - previous.time < frame.time - wanted:
                nearest = previous
            times.append(float(nearest.time))
            pictures.append(nearest.pixels)
            wanted += STEP
        previous = frame
    return Samples(np.array(times), np.stack(pictures))


def load_samples(video: Path) -> Samples:
    """Read the saved pictures, or decode the video and save them on the first run.

    mmap_mode="r" leaves the pictures on disk and reads only the parts that are used.
    """
    CACHE.mkdir(exist_ok=True)
    times_file = CACHE / f"{video.stem}.times.npy"
    pictures_file = CACHE / f"{video.stem}.pictures.npy"
    if not times_file.exists():
        samples = sample(video)
        np.save(pictures_file, samples.pictures)
        np.save(times_file, samples.times)  # written last: its presence means "complete"
    return Samples(np.load(times_file), np.load(pictures_file, mmap_mode="r"))
