"""Experiment 08, controlled part: does the near/far split work when the answer is known?

Run with:  python experiments/on_court_clip_test.py

Builds clips with three small players moving far away for the whole clip, and one big person who
walks near the lens only between seconds 4 and 6, at 30 and 60 fps. The far motion must land in
`far`, the big person in `near`, nothing may appear in a still clip, and the two frame rates must
give about the same numbers. A pass shows the logic works, not that the thresholds suit a gym.
"""

import tempfile
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from on_court_motion import COLUMNS, ROWS, moving_share, per_second, pixel_threshold, split
from sampled_frames import sample

WIDTH, HEIGHT, SECONDS = 640, 360, 10
NEAR_FROM, NEAR_TO = 4, 6


def write_clip(path: Path, fps: int, moving: bool) -> None:
    rng = np.random.default_rng(3)  # fixed seed: the same grain every run
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        assert isinstance(stream, av.VideoStream)
        stream.cctx.width, stream.cctx.height, stream.cctx.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.cctx.bit_rate = 8_000_000
        for number in range(SECONDS * fps):
            t = number / fps
            view = np.full((HEIGHT, WIDTH), 150.0)
            for k in range(3):  # far players, 45 px tall: an eighth of the picture
                x = int(230 + 90 * k + (25 * np.sin(4 * t + k) if moving else 0))
                view[170:215, x : x + 14] = 50
            if moving and NEAR_FROM <= t < NEAR_TO:  # one near person, half the picture tall
                x = int(30 + 60 * (t - NEAR_FROM))
                view[150:340, x : x + 70] = 60
            view += rng.normal(0, 2, view.shape)
            grey = np.clip(view, 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(np.dstack([grey] * 3), format="rgb24")
            frame.pts, frame.time_base = number, Fraction(1, fps)
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def measure(fps: int, moving: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Far and near motion per second, as a share of the whole picture."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "clip.mp4"
        write_clip(path, fps, moving)
        samples = sample(path)
    motion = split(moving_share(samples.pictures, pixel_threshold(samples.pictures)))
    times = samples.times[:-1]
    cells = ROWS * COLUMNS
    far = per_second(motion.far.sum(axis=(1, 2)) / cells, times, SECONDS)
    near = per_second(motion.near.sum(axis=(1, 2)) / cells, times, SECONDS)
    return far, near


def main() -> None:
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    results = {fps: measure(fps) for fps in (30, 60)}
    for fps, (far, near) in results.items():
        print(f"{fps} fps  far:  {far}\n        near: {near}")
        with_near = near[NEAR_FROM:NEAR_TO]
        without = np.delete(near, range(NEAR_FROM - 1, NEAR_TO + 1))
        assert with_near.min() > 0, "the near person was not seen as near"
        assert without.max() == 0, "far players were taken for a near person"
        assert far.min() > 0, "the far players were lost"
        ratio = far[NEAR_FROM:NEAR_TO].mean() / np.delete(far, range(NEAR_FROM, NEAR_TO)).mean()
        assert 0.7 < ratio < 1.3, f"the near person leaked into far motion ({ratio:.2f})"
    ratio = results[60][0].mean() / results[30][0].mean()
    print(f"far motion at 60 fps / 30 fps: {ratio:.2f}")
    assert 0.9 < ratio < 1.1, "the frame rate changes the answer"
    still_far, still_near = measure(30, moving=False)
    assert still_far.max() == 0 and still_near.max() == 0, "motion found in a still clip"
    print("all checks passed")


if __name__ == "__main__":
    main()
