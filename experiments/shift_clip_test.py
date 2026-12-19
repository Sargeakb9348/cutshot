"""Experiment 05: check the camera-bump detector on generated clips whose answer is known.

Run with:  python experiments/shift_clip_test.py [--out PNG]

A controlled check, not an exploration: experiments 03 and 04 tuned the bump detector on one
real file with four events. Here we build short clips in which the whole picture shifts at a
known moment, by a known number of pixels, and either stays shifted (a bump) or snaps back
(a wobble). Then we run the detector from bump_persistence.py and compare its answer with the
truth. The clips vary the shift size, the scene (textured or plain), and the frame rate.

Nothing here is product code, and a pass only shows the logic works on synthetic pictures: real
gyms are not sinusoids, so the thresholds still need real footage.
"""

import argparse
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import matplotlib

matplotlib.use("Agg")
import drift_scan  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from bump_persistence import analyse, classify, median_picture  # noqa: E402
from numpy.typing import NDArray  # noqa: E402

WIDTH, HEIGHT = 640, 360
SECONDS = 20
EVENT_AT = 8.0  # when the shift happens, seconds from the start
MARGIN = 140  # extra picture around the visible window, so the window can slide by up to this
SHAKE_HZ = 6.0  # how fast the camera rattles after the knock
SHAKE_DECAY = 0.15  # seconds for the rattle to fade to about a third
# Shift sizes in pixels of the 640-wide picture: 0.5 %, 1 %, 2 %, 5 % and 10 % of the width.
SHIFTS = [3, 6, 13, 32, 64]
FRAME_RATES = [30, 60]
SCENES = ["textured", "plain"]
MODES = ["stay", "return"]


def make_scene(kind: str) -> NDArray[np.float64]:
    """A grey picture larger than the visible window. 'textured' is busy, 'plain' is a flat wall
    with two court lines, which is the hard case for any test that looks at changed regions."""
    rng = np.random.default_rng(7)  # fixed seed: the same scene every run
    height, width = HEIGHT + 2 * MARGIN, WIDTH + 2 * MARGIN
    y, x = np.mgrid[0:height, 0:width] / np.array([height, width])[:, None, None]
    amplitude = 30.0 if kind == "textured" else 2.0
    picture = np.full((height, width), 128.0)
    for _ in range(14):  # a sum of random waves looks like smooth, blotchy texture
        fx, fy = rng.uniform(1, 14, 2)
        phase = rng.uniform(0, 2 * np.pi)
        picture += amplitude * np.sin(2 * np.pi * (fx * x + fy * y) + phase) / 3
    picture[MARGIN + 200 : MARGIN + 204, :] = 235  # a court line across the picture
    picture[:, MARGIN + 320 : MARGIN + 324] = 235  # and one up it
    return picture


def offset_at(t: float, size: int, mode: str) -> tuple[float, float]:
    """Camera offset in pixels (x, y) at time t. Before EVENT_AT it is zero. After it the camera
    rattles and settles: at `size` for a bump ('stay'), or back at zero for a wobble ('return')."""
    if t < EVENT_AT:
        return 0.0, 0.0
    since = t - EVENT_AT
    rattle = size * np.exp(-since / SHAKE_DECAY) * np.sin(2 * np.pi * SHAKE_HZ * since)
    final = size if mode == "stay" else 0
    value = final + rattle
    return float(value), float(value) * 0.5  # slightly more sideways than up and down


def write_clip(path: Path, scene: NDArray[np.float64], size: int, mode: str, fps: int) -> None:
    rng = np.random.default_rng(11)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        assert isinstance(stream, av.VideoStream)
        stream.cctx.width, stream.cctx.height, stream.cctx.pix_fmt = WIDTH, HEIGHT, "yuv420p"
        stream.cctx.bit_rate = 8_000_000  # high, so compression blur does not dominate
        for number in range(SECONDS * fps):
            t = number / fps
            dx, dy = offset_at(t, size, mode)
            top, left = MARGIN + round(dy), MARGIN + round(dx)
            view = scene[top : top + HEIGHT, left : left + WIDTH].copy()
            # Three dark "players" that move about the picture whatever the camera does.
            for k in range(3):
                px = int(150 + 170 * k + 60 * np.sin(1.3 * t + k))
                py = int(150 + 30 * np.sin(0.9 * t + 2 * k))
                view[py : py + 70, px : px + 28] = 40
            view += rng.normal(0, 2, view.shape)  # camera grain
            grey = np.clip(view, 0, 255).astype(np.uint8)
            frame = av.VideoFrame.from_ndarray(np.dstack([grey] * 3), format="rgb24")
            frame.pts = number
            frame.time_base = Fraction(1, fps)
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@dataclass
class Outcome:
    verdict: str  # what happened relative to the truth
    classifications: list[str]  # classification of every event the detector found
    view_change: float | None  # biggest before/after change among the events
    view_cells: float | None  # share of grid cells that differ, for that same event
    true_view_change: float  # before/after change measured at the known moment, event or not


def judge(path: Path, mode: str, detector: str) -> Outcome:
    if detector == "grid":  # experiments 03 to 05: grid flag, persistence, then view check
        grid = analyse(path)
        frames, times = grid.frames, grid.times
        classifications = [classify(e) for e in grid.events]
        measured = [(e.view_change, e.view_cells) for e in grid.events]
    else:  # experiment 06: background drift scan
        drift = drift_scan.run(path)
        frames, times = drift.frames, drift.times
        classifications = [e.classification for e in drift.events]
        measured = [(e.view_change, e.view_cells) for e in drift.events]
    # Report the event with the biggest view change.
    present = [m for m in measured if m[0] is not None]
    best = max(present, key=lambda m: m[0] or 0.0) if present else (None, None)
    before = median_picture(frames, times, EVENT_AT - 3, EVENT_AT - 0.2)
    after = median_picture(frames, times, EVENT_AT + 1.5, EVENT_AT + 3.5)
    assert before is not None and after is not None
    truth = float(np.abs(after - before).mean())
    if mode == "stay":
        if not classifications:
            verdict = "missed"  # a real bump the detector did not flag at all
        elif "moved" in classifications:
            verdict = "found"
        else:
            verdict = "wrong classification"  # flagged, but called a wobble
    else:
        verdict = "false bump" if "moved" in classifications else "ok"
    return Outcome(verdict, classifications, best[0], best[1], truth)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("shift_clip_test.png"))
    parser.add_argument("--detector", choices=["grid", "drift"], default="grid")
    args = parser.parse_args()

    scenes = {kind: make_scene(kind) for kind in SCENES}
    results: dict[tuple[int, str, str, int], Outcome] = {}
    with tempfile.TemporaryDirectory() as folder:
        for fps in FRAME_RATES:
            for kind in SCENES:
                for mode in MODES:
                    for size in SHIFTS:
                        path = Path(folder) / f"{kind}_{mode}_{size}_{fps}.mp4"
                        write_clip(path, scenes[kind], size, mode, fps)
                        results[fps, kind, mode, size] = judge(path, mode, args.detector)
                        path.unlink()  # keep the temp folder small

    print(
        "fps scene     mode    shift  verdict               events                  "
        "view  cells  true_view"
    )
    for (fps, kind, mode, size), o in results.items():
        view = "  n/a" if o.view_change is None else f"{o.view_change:5.1f}"
        cells = " n/a" if o.view_cells is None else f"{o.view_cells:4.2f}"
        print(
            f"{fps:3d} {kind:9s} {mode:7s} {size:4d}px {o.verdict:21s} "
            f"{','.join(o.classifications) or '-':23s} {view}  {cells}  {o.true_view_change:6.1f}"
        )

    colours = {
        "found": "#7fc97f",
        "ok": "#7fc97f",
        "missed": "#e41a1c",
        "wrong classification": "#fdc086",
        "false bump": "#e41a1c",
    }
    figure, axes = plt.subplots(1, len(FRAME_RATES), figsize=(14, 3.6), squeeze=False)
    for axis, fps in zip(axes[0], FRAME_RATES, strict=True):
        rows = [(kind, mode) for kind in SCENES for mode in MODES]
        for r, (kind, mode) in enumerate(rows):
            for c, size in enumerate(SHIFTS):
                o = results[fps, kind, mode, size]
                axis.add_patch(plt.Rectangle((c, r), 1, 1, color=colours[o.verdict]))
                axis.text(
                    c + 0.5,
                    r + 0.5,
                    f"{o.verdict}\ntrue {o.true_view_change:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                )
        axis.set_xlim(0, len(SHIFTS))
        axis.set_ylim(len(rows), 0)
        axis.set_xticks(
            [c + 0.5 for c in range(len(SHIFTS))], [f"{s}px\n({s / WIDTH:.1%})" for s in SHIFTS]
        )
        axis.set_yticks([r + 0.5 for r in range(len(rows))], [f"{k}, {m}" for k, m in rows])
        axis.set_title(f"{fps} fps")
        axis.set_xlabel("shift size (share of picture width)")
    figure.suptitle(
        f"Generated shift clips, {args.detector} detector: "
        "green is right, orange is misclassified, red is wrong"
    )
    figure.tight_layout()
    figure.savefig(args.out, dpi=120)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
